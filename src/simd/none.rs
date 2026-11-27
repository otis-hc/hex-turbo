//! The `simd` module where no vector kernel can run: targets other than x86,
//! and soft-float x86, where rustc refuses vector target features. Every call
//! falls back to scalar.

use crate::{Config, Error};

#[inline]
pub(crate) const fn encode(_: Config, _: &[u8], _: &mut [u8]) -> bool {
    false
}

#[inline]
pub(crate) const fn decode(_: &[u8], _: &mut [u8]) -> Option<Result<(), Error>> {
    None
}
