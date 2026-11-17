//! [`Engine`], the built-in engines, and the per-call kernel dispatch.

use crate::{Error, scalar};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::simd;

/// What the kernels need to know: the case they encode to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Config {
    pub uppercase: bool,
}

/// A stateless hex encoder/decoder.
///
/// `Engine` is `Copy` and holds no state, so it can be shared freely across
/// threads. Decoding accepts either case on both engines.
///
/// # Examples
///
/// ```rust
/// # #[cfg(feature = "std")]
/// # {
/// use hex_turbo::LOWER_CASE;
///
/// let encoded = LOWER_CASE.encode(b"Hello world");
/// assert_eq!(encoded, "48656c6c6f20776f726c64");
///
/// let decoded = LOWER_CASE.decode(&encoded).unwrap();
/// assert_eq!(decoded, b"Hello world");
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Engine {
    pub(crate) config: Config,
}

/// RFC 4648 §8 alphabet, encoding to `[0-9a-f]`.
pub const LOWER_CASE: Engine = Engine {
    config: Config { uppercase: false },
};

/// RFC 4648 §8 alphabet, encoding to `[0-9A-F]`.
pub const UPPER_CASE: Engine = Engine {
    config: Config { uppercase: true },
};

impl Engine {
    /// Exact output length for encoding `input_len` bytes.
    ///
    /// Saturates at `usize::MAX` instead of wrapping, which only a fabricated
    /// `input_len` can reach; the slice APIs then report
    /// [`Error::BufferTooSmall`].
    #[inline]
    #[must_use]
    pub const fn encoded_len(&self, input_len: usize) -> usize {
        input_len.saturating_mul(2)
    }

    /// Exact output length for decoding `encoded_len` hex characters.
    #[inline]
    #[must_use]
    pub const fn decoded_len(&self, encoded_len: usize) -> usize {
        encoded_len / 2
    }

    /// Encodes `input` into `output` without allocating.
    ///
    /// Returns the number of bytes written, which is always
    /// [`Engine::encoded_len`]. Bytes of `output` past that are untouched.
    ///
    /// # Errors
    ///
    /// [`Error::BufferTooSmall`] if `output` is shorter than
    /// [`Engine::encoded_len`].
    #[inline]
    pub fn encode_slice<T: AsRef<[u8]>>(
        &self,
        input: T,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let input = input.as_ref();
        if input.is_empty() {
            return Ok(0);
        }

        let req_len = self.encoded_len(input.len());
        let dst = output.get_mut(..req_len).ok_or(Error::BufferTooSmall)?;
        self.encode_dispatch(input, dst);
        Ok(req_len)
    }

    /// Decodes `input` into `output` without allocating.
    ///
    /// Returns the number of bytes written, which is always
    /// [`Engine::decoded_len`]. On error, the first [`Engine::decoded_len`]
    /// bytes of `output` are unspecified.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] if `input` has an odd length;
    /// [`Error::BufferTooSmall`] if `output` is shorter than
    /// [`Engine::decoded_len`]; [`Error::InvalidCharacter`] if `input` is not
    /// valid hex.
    #[inline]
    pub fn decode_slice<T: AsRef<[u8]>>(
        &self,
        input: T,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let input = input.as_ref();
        if input.is_empty() {
            return Ok(0);
        }
        if !input.len().is_multiple_of(2) {
            return Err(Error::InvalidLength);
        }

        let req_len = self.decoded_len(input.len());
        let dst = output.get_mut(..req_len).ok_or(Error::BufferTooSmall)?;
        Self::decode_dispatch(input, dst)?;
        Ok(req_len)
    }

    /// Encodes `input` into a new `String`.
    ///
    /// # Examples
    ///
    /// ```
    /// use hex_turbo::LOWER_CASE;
    /// assert_eq!(LOWER_CASE.encode(b"hello"), "68656c6c6f");
    /// ```
    #[inline]
    #[cfg(feature = "std")]
    pub fn encode<T: AsRef<[u8]>>(&self, input: T) -> String {
        let input = input.as_ref();
        let mut out = vec![0u8; self.encoded_len(input.len())];
        self.encode_dispatch(input, &mut out);
        // Every kernel emits ASCII; a kernel bug yields an empty string, not UB.
        String::from_utf8(out).unwrap_or_default()
    }

    /// Decodes `input` into a new `Vec<u8>`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid hex.
    ///
    /// # Examples
    ///
    /// ```
    /// use hex_turbo::LOWER_CASE;
    /// assert_eq!(LOWER_CASE.decode("68656C6c6f").unwrap(), b"hello");
    /// ```
    #[inline]
    #[cfg(feature = "std")]
    pub fn decode<T: AsRef<[u8]>>(&self, input: T) -> Result<Vec<u8>, Error> {
        let input = input.as_ref();
        if !input.len().is_multiple_of(2) {
            return Err(Error::InvalidLength);
        }
        let mut out = vec![0u8; self.decoded_len(input.len())];
        Self::decode_dispatch(input, &mut out)?;
        Ok(out)
    }

    /// Encodes `input` and appends it to `output`.
    #[inline]
    #[cfg(feature = "std")]
    pub fn encode_string<T: AsRef<[u8]>>(&self, input: T, output: &mut String) {
        // Not encoded in place: rebuilding `output` would re-validate all of it
        // on every append.
        output.push_str(&self.encode(input));
    }

    /// Decodes `input` and appends the result to `output`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid hex. `output` is left unchanged on error.
    #[inline]
    #[cfg(feature = "std")]
    pub fn decode_vec<T: AsRef<[u8]>>(&self, input: T, output: &mut Vec<u8>) -> Result<(), Error> {
        let input = input.as_ref();
        if !input.len().is_multiple_of(2) {
            return Err(Error::InvalidLength);
        }
        let start = output.len();
        output.resize(start.saturating_add(self.decoded_len(input.len())), 0);
        Self::decode_dispatch(input, &mut output[start..]).inspect_err(|_| output.truncate(start))
    }

    // A kernel is entered only once it beats the one below it: VBMI needs a
    // whole 64-byte step, AVX2 a 32-byte one.
    #[inline]
    fn encode_dispatch(self, input: &[u8], dst: &mut [u8]) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let len = input.len();
            if len >= 64
                && let Some(vbmi) = simd::Avx512Vbmi::get()
            {
                return simd::avx512_vbmi::encode_slice_avx512_vbmi(vbmi, self.config, input, dst);
            }
            if len >= 32
                && let Some(avx2) = simd::Avx2::get()
            {
                return simd::avx2::encode_slice_avx2(avx2, self.config, input, dst);
            }
        }

        scalar::encode_slice(self.config, input, dst);
    }

    /// `input` has an even length.
    #[inline]
    fn decode_dispatch(input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            let len = input.len();
            if len >= 64
                && let Some(vbmi) = simd::Avx512Vbmi::get()
            {
                return simd::avx512_vbmi::decode_slice_avx512_vbmi(vbmi, input, dst);
            }
            if len >= 32
                && let Some(avx2) = simd::Avx2::get()
            {
                return simd::avx2::decode_slice_avx2(avx2, input, dst);
            }
        }

        scalar::decode_slice(input, dst)
    }

    /// Encodes with the scalar kernel directly.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`].
    #[cfg(feature = "unstable")]
    pub fn encode_scalar(&self, input: &[u8], dst: &mut [u8]) {
        scalar::encode_slice(self.config, input, dst);
    }

    /// Decodes with the scalar kernel directly, returning the bytes written.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid hex.
    #[cfg(feature = "unstable")]
    pub fn decode_scalar(&self, input: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        decode_raw(input, dst, scalar::decode_slice)
    }

    /// Encodes with the AVX2 kernel directly.
    ///
    /// Returns `None`, writing nothing, where this CPU has no AVX2.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`].
    #[cfg(all(feature = "unstable", any(target_arch = "x86", target_arch = "x86_64")))]
    #[must_use]
    pub fn encode_avx2(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        let avx2 = simd::Avx2::get()?;
        simd::avx2::encode_slice_avx2(avx2, self.config, input, dst);
        Some(())
    }

    /// Decodes with the AVX2 kernel directly, returning the bytes written.
    ///
    /// Returns `None`, writing nothing, where this CPU has no AVX2.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid hex.
    #[cfg(all(feature = "unstable", any(target_arch = "x86", target_arch = "x86_64")))]
    pub fn decode_avx2(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        let avx2 = simd::Avx2::get()?;
        Some(decode_raw(input, dst, |i, d| {
            simd::avx2::decode_slice_avx2(avx2, i, d)
        }))
    }

    /// Encodes with the AVX-512 VBMI kernel directly.
    ///
    /// Returns `None`, writing nothing, where this CPU lacks any of
    /// `avx512f`, `avx512bw` and `avx512vbmi`.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::encoded_len`].
    #[cfg(all(feature = "unstable", any(target_arch = "x86", target_arch = "x86_64")))]
    #[must_use]
    pub fn encode_avx512_vbmi(&self, input: &[u8], dst: &mut [u8]) -> Option<()> {
        let vbmi = simd::Avx512Vbmi::get()?;
        simd::avx512_vbmi::encode_slice_avx512_vbmi(vbmi, self.config, input, dst);
        Some(())
    }

    /// Decodes with the AVX-512 VBMI kernel directly, returning the bytes
    /// written.
    ///
    /// Returns `None`, writing nothing, where this CPU lacks any of
    /// `avx512f`, `avx512bw` and `avx512vbmi`.
    ///
    /// # Panics
    ///
    /// If `dst` is shorter than [`Engine::decoded_len`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLength`] or [`Error::InvalidCharacter`] if `input` is not
    /// valid hex.
    #[cfg(all(feature = "unstable", any(target_arch = "x86", target_arch = "x86_64")))]
    pub fn decode_avx512_vbmi(&self, input: &[u8], dst: &mut [u8]) -> Option<Result<usize, Error>> {
        let vbmi = simd::Avx512Vbmi::get()?;
        Some(decode_raw(input, dst, |i, d| {
            simd::avx512_vbmi::decode_slice_avx512_vbmi(vbmi, i, d)
        }))
    }
}

/// Runs a raw decode kernel with the length checks the slice API makes,
/// panicking instead of erroring on a short `dst`.
#[cfg(feature = "unstable")]
fn decode_raw(
    input: &[u8],
    dst: &mut [u8],
    kernel: impl FnOnce(&[u8], &mut [u8]) -> Result<(), Error>,
) -> Result<usize, Error> {
    if !input.len().is_multiple_of(2) {
        return Err(Error::InvalidLength);
    }
    let len = input.len() / 2;
    kernel(input, &mut dst[..len])?;
    Ok(len)
}
