/// Errors returned by the encode and decode entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The input has an odd length; hex is two characters per byte.
    InvalidLength,

    /// The input contains a byte outside `[0-9a-fA-F]`.
    InvalidCharacter,

    /// The output buffer passed to a slice API is too small.
    BufferTooSmall,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::InvalidLength => "invalid hex input length",
            Self::InvalidCharacter => "invalid character in hex input",
            Self::BufferTooSmall => "destination buffer is too small",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Error {}
