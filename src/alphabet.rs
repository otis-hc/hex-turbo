//! Hex alphabets and the lookup tables every kernel reads from them.

use core::fmt;

const LOWER_CHARS: &[u8; 16] = b"0123456789abcdef";
const UPPER_CHARS: &[u8; 16] = b"0123456789ABCDEF";

/// Character -> nibble for RFC 4648 hex in either case, `0xFF` if invalid.
pub(crate) const RFC4648_DECODE: [u8; 256] = {
    let mut table = [0xFFu8; 256];
    let mut i: u8 = 0;
    while i < 16 {
        table[LOWER_CHARS[i as usize] as usize] = i;
        table[UPPER_CHARS[i as usize] as usize] = i;
        i += 1;
    }
    table
};

/// One byte -> its two characters, the first in the low byte.
const fn pair_table(chars: &[u8; 16]) -> [u16; 256] {
    let mut table = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (chars[i >> 4] as u16) | ((chars[i & 0x0F] as u16) << 8);
        i += 1;
    }
    table
}

#[cfg(any(
    target_feature = "sse2",
    all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    )
))]
pub(crate) use rows::{Row, Rows};

/// Per-high-nibble tables for the AVX2, SSSE3 and SIMD128 decoders.
#[cfg(any(
    target_feature = "sse2",
    all(
        target_arch = "wasm32",
        any(target_feature = "simd128", feature = "wasm-simd")
    )
))]
mod rows {
    /// The characters sharing one high nibble.
    #[derive(Clone, Copy)]
    pub(crate) struct Row {
        /// The high nibble, in place: XOR-ing it out leaves exactly this
        /// row's characters below 16.
        pub key: u8,
        /// Low nibble -> `0x10 | nibble` for a character of the alphabet,
        /// else 0.
        pub table: [u8; 16],
    }

    /// The rows an alphabet uses, ascending. Visible ASCII has six.
    #[derive(Clone, Copy)]
    pub(crate) struct Rows {
        rows: [Row; 6],
        len: usize,
    }

    impl Rows {
        /// From character -> nibble, `0xFF` if invalid, for an alphabet of
        /// visible ASCII.
        pub(crate) const fn new(decode: &[u8; 256]) -> Self {
            let empty = Row {
                key: 0,
                table: [0; 16],
            };
            let mut rows = [empty; 6];
            let mut len = 0;
            let mut hi: u8 = 2;
            while hi < 8 {
                let mut row = Row {
                    key: hi << 4,
                    table: [0; 16],
                };
                let mut used = false;
                let mut lo = 0;
                while lo < 16 {
                    let nibble = decode[(hi as usize) << 4 | lo];
                    if nibble != 0xFF {
                        row.table[lo] = 0x10 | nibble;
                        used = true;
                    }
                    lo += 1;
                }
                if used {
                    rows[len] = row;
                    len += 1;
                }
                hi += 1;
            }
            Self { rows, len }
        }

        #[inline]
        pub(crate) const fn as_slice(&self) -> &[Row] {
            self.rows.split_at(self.len).0
        }
    }
}

const fn same_chars(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut i = 0;
    while i < 16 {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// A hex alphabet and the lookup tables derived from it.
///
/// The RFC 4648 lower and upper case alphabets back the built-in engines; any
/// other 16-character set goes through [`Alphabet::new`] and
/// [`Engine::custom`](crate::Engine::custom).
///
/// # Examples
///
/// ```
/// use hex_turbo::{Alphabet, Engine};
///
/// // Yubico's ModHex, which types the same on every keyboard layout.
/// static MODHEX: Alphabet = match Alphabet::new(b"cbdefghijklnrtuv") {
///     Some(a) => a,
///     None => unreachable!(),
/// };
/// static ENGINE: Engine = Engine::custom(&MODHEX);
///
/// # #[cfg(feature = "std")] {
/// assert_eq!(ENGINE.encode(b"hi"), "hjhk");
/// assert_eq!(ENGINE.decode("hjhk").unwrap(), b"hi");
/// # }
/// ```
pub struct Alphabet {
    /// RFC 4648 hex decoded in either case, by the arithmetic scalar, AVX2,
    /// SSSE3 and SIMD128 decoders. Otherwise exactly `chars` decode, through
    /// the tables.
    either_case: bool,
    /// Also every vector encoder's table, which AVX2 and VBMI broadcast.
    chars: [u8; 16],
    /// The scalar encoder's table.
    pairs: [u16; 256],
    /// Character -> nibble, `0xFF` if invalid. The low 128 entries are the
    /// VBMI decoder's `vpermi2b` table.
    decode: [u8; 256],
    #[cfg(any(
        target_feature = "sse2",
        all(
            target_arch = "wasm32",
            any(target_feature = "simd128", feature = "wasm-simd")
        )
    ))]
    rows: Rows,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    neon_decode: crate::simd::neon::DecodeTable,
}

impl Alphabet {
    /// Builds the tables without validating; callers uphold [`Alphabet::new`]'s
    /// rules, and set `either_case` only for the RFC 4648 characters.
    #[allow(clippy::cast_possible_truncation)] // `i < 16`
    const fn build(chars: &[u8; 16], either_case: bool) -> Self {
        let decode = if either_case {
            RFC4648_DECODE
        } else {
            let mut decode = [0xFFu8; 256];
            let mut i = 0;
            while i < 16 {
                decode[chars[i] as usize] = i as u8;
                i += 1;
            }
            decode
        };

        Self {
            either_case,
            chars: *chars,
            pairs: pair_table(chars),
            decode,
            #[cfg(any(
                target_feature = "sse2",
                all(
                    target_arch = "wasm32",
                    any(target_feature = "simd128", feature = "wasm-simd")
                )
            ))]
            rows: Rows::new(&decode),
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            neon_decode: crate::simd::neon::decode_table(&decode),
        }
    }

    /// Builds a custom alphabet from 16 characters, nibble 0 first.
    ///
    /// Returns `None` unless every character is visible ASCII (`!`..=`~`) and
    /// distinct from the other 15. The VBMI decoder relies on the first.
    ///
    /// The tables take under 1 KiB; build this once into a `static`:
    ///
    /// ```
    /// use hex_turbo::Alphabet;
    ///
    /// static MODHEX: Alphabet = match Alphabet::new(b"cbdefghijklnrtuv") {
    ///     Some(a) => a,
    ///     None => unreachable!(),
    /// };
    /// # let _ = &MODHEX;
    /// ```
    ///
    /// A custom alphabet decodes exactly its 16 characters. The RFC 4648
    /// characters, in either case, instead yield an alphabet identical to the
    /// built-in one: it decodes both cases, on every kernel. For one case only,
    /// use [`LOWER_CASE_STRICT`](crate::LOWER_CASE_STRICT) or
    /// [`UPPER_CASE_STRICT`](crate::UPPER_CASE_STRICT).
    #[must_use]
    pub const fn new(chars: &[u8; 16]) -> Option<Self> {
        let mut seen = [false; 128];
        let mut i = 0;
        while i < 16 {
            let c = chars[i];
            if c < b'!' || c > b'~' || seen[c as usize] {
                return None;
            }
            seen[c as usize] = true;
            i += 1;
        }
        let rfc4648 = same_chars(chars, LOWER_CHARS) || same_chars(chars, UPPER_CHARS);
        Some(Self::build(chars, rfc4648))
    }

    /// The 16 characters, nibble 0 first.
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.chars
    }

    #[inline]
    pub(crate) const fn decodes_either_case(&self) -> bool {
        self.either_case
    }

    #[inline]
    pub(crate) const fn pairs(&self) -> &[u16; 256] {
        &self.pairs
    }

    #[inline]
    pub(crate) const fn decode_table(&self) -> &[u8; 256] {
        &self.decode
    }

    /// The rows the AVX2, SSSE3 and SIMD128 decoders look custom and strict
    /// alphabets up in.
    #[cfg(any(
        target_feature = "sse2",
        all(
            target_arch = "wasm32",
            any(target_feature = "simd128", feature = "wasm-simd")
        )
    ))]
    #[inline]
    pub(crate) const fn rows(&self) -> &[Row] {
        self.rows.as_slice()
    }

    /// The NEON decoder's table.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    pub(crate) const fn neon_decode_table(&self) -> &crate::simd::neon::DecodeTable {
        &self.neon_decode
    }
}

/// Prints the characters and case handling, not the tables.
impl fmt::Debug for Alphabet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Alphabet")
            .field(
                "chars",
                &core::str::from_utf8(&self.chars).unwrap_or_default(),
            )
            .field("either_case", &self.either_case)
            .finish_non_exhaustive()
    }
}

pub(crate) static LOWER_TABLE: Alphabet = Alphabet::build(LOWER_CHARS, true);
pub(crate) static UPPER_TABLE: Alphabet = Alphabet::build(UPPER_CHARS, true);

pub(crate) static LOWER_STRICT_TABLE: Alphabet = Alphabet::build(LOWER_CHARS, false);
pub(crate) static UPPER_STRICT_TABLE: Alphabet = Alphabet::build(UPPER_CHARS, false);
