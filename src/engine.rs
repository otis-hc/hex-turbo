//! [`Engine`], the built-in engines, and the per-call kernel dispatch.

use crate::{Alphabet, Error, alphabet, scalar, simd};

/// What the kernels need to know: the alphabet tables.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Config {
    pub alphabet: &'static Alphabet,
}

/// A stateless hex encoder/decoder over an [`Alphabet`].
///
/// `Engine` is `Copy` and holds no state, so it can be shared freely across
/// threads. [`LOWER_CASE`] and [`UPPER_CASE`] decode either case;
/// [`LOWER_CASE_STRICT`] and [`UPPER_CASE_STRICT`] only their own.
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

/// RFC 4648 §8 alphabet, encoding to `[0-9a-f]` and decoding either case.
pub const LOWER_CASE: Engine = Engine::custom(&alphabet::LOWER_TABLE);

/// RFC 4648 §8 alphabet, encoding to `[0-9A-F]` and decoding either case.
pub const UPPER_CASE: Engine = Engine::custom(&alphabet::UPPER_TABLE);

/// As [`LOWER_CASE`], but decodes only `[0-9a-f]`.
///
/// Every byte string then has exactly one accepted encoding, so encoded text
/// can be compared or hashed in place of the bytes.
///
/// The vector kernels decode it about as fast as [`LOWER_CASE`], the scalar
/// one up to ~1.6x slower.
///
/// # Examples
///
/// ```
/// use hex_turbo::{Error, LOWER_CASE_STRICT};
///
/// let mut out = [0u8; 2];
/// assert_eq!(LOWER_CASE_STRICT.decode_slice("beef", &mut out), Ok(2));
/// assert_eq!(
///     LOWER_CASE_STRICT.decode_slice("beEf", &mut out),
///     Err(Error::InvalidCharacter)
/// );
/// ```
pub const LOWER_CASE_STRICT: Engine = Engine::custom(&alphabet::LOWER_STRICT_TABLE);

/// As [`UPPER_CASE`], but decodes only `[0-9A-F]`; see [`LOWER_CASE_STRICT`].
pub const UPPER_CASE_STRICT: Engine = Engine::custom(&alphabet::UPPER_STRICT_TABLE);

impl Engine {
    /// Builds an engine over a custom [`Alphabet`].
    ///
    /// The alphabet must be `'static`; since [`Alphabet::new`] is a `const fn`,
    /// the usual home is a `static` (a runtime alphabet can use `Box::leak`).
    ///
    /// # Performance
    ///
    /// Every kernel encodes and decodes a custom alphabet. Encoding runs at full
    /// speed everywhere, and so does decoding on AVX-512 VBMI and NEON, which
    /// are table lookups; NEON adds one lookup if the characters span 64 code
    /// points or more. AVX2, SSSE3 and SIMD128 decode one lookup per high
    /// nibble the alphabet uses, one to six in visible ASCII: with two, as in
    /// most alphabets of letter or digit ranges, about as fast as the built-in
    /// alphabet; with six, ~40% of that, still ~3x scalar.
    ///
    /// # Examples
    ///
    /// ```
    /// use hex_turbo::{Alphabet, Engine};
    ///
    /// static MODHEX: Alphabet = match Alphabet::new(b"cbdefghijklnrtuv") {
    ///     Some(a) => a,
    ///     None => unreachable!(),
    /// };
    /// static ENGINE: Engine = Engine::custom(&MODHEX);
    ///
    /// # #[cfg(feature = "std")] {
    /// let encoded = ENGINE.encode(b"Hello world");
    /// assert_eq!(ENGINE.decode(&encoded).unwrap(), b"Hello world");
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn custom(alphabet: &'static Alphabet) -> Self {
        Self {
            config: Config { alphabet },
        }
    }

    /// The alphabet this engine encodes and decodes with.
    #[inline]
    #[must_use]
    pub const fn alphabet(&self) -> &'static Alphabet {
        self.config.alphabet
    }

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
        self.decode_dispatch(input, dst)?;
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
        self.decode_dispatch(input, &mut out)?;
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
        self.decode_dispatch(input, &mut output[start..])
            .inspect_err(|_| output.truncate(start))
    }

    #[inline]
    fn encode_dispatch(self, input: &[u8], dst: &mut [u8]) {
        if !simd::encode(self.config, input, dst) {
            scalar::encode_slice(self.config, input, dst);
        }
    }

    /// `input` has an even length.
    #[inline]
    fn decode_dispatch(self, input: &[u8], dst: &mut [u8]) -> Result<(), Error> {
        simd::decode(self.config, input, dst)
            .unwrap_or_else(|| scalar::decode_slice(self.config, input, dst))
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
        decode_raw(input, dst, |i, d| scalar::decode_slice(self.config, i, d))
    }
}

/// Runs a raw decode kernel with the length checks the slice API makes,
/// panicking instead of erroring on a short `dst`.
#[cfg(feature = "unstable")]
pub(crate) fn decode_raw(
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
