use std::ops::Range;

use fancy_regex::{Error, Regex, RegexBuilder};

use super::{digits::Digits, plain::Plain};

/// The pattern of GPT-2. Some files only say that they use it.
pub(crate) const GPT2: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// Punctuation that came after Unicode 8. Hugging Face's library does not know it, and
/// models were trained that way. For the same reason, two characters are added below.
const NEWER: &str = concat!(
    r"\x{61D}\x{9FD}\x{A76}\x{C77}\x{C84}\x{1B4E}\x{1B4F}\x{1B7D}-\x{1B7F}\x{2E43}-\x{2E4F}",
    r"\x{2E52}-\x{2E5D}\x{10D6E}\x{10EAD}\x{10F55}-\x{10F59}\x{10F86}-\x{10F89}\x{113D4}",
    r"\x{113D5}\x{113D7}\x{113D8}\x{1144B}-\x{1144F}\x{1145A}\x{1145B}\x{1145D}",
    r"\x{11660}-\x{1166C}\x{116B9}\x{1183B}\x{11944}-\x{11946}\x{119E2}\x{11A3F}-\x{11A46}",
    r"\x{11A9A}-\x{11A9C}\x{11A9E}-\x{11AA2}\x{11B00}-\x{11B09}\x{11BE1}\x{11C41}-\x{11C45}",
    r"\x{11C70}\x{11C71}\x{11EF7}\x{11EF8}\x{11F43}-\x{11F4F}\x{11FFF}\x{12FF1}\x{12FF2}",
    r"\x{16D6D}-\x{16D6F}\x{16E97}-\x{16E9A}\x{16FE2}\x{1E5FF}\x{1E95E}\x{1E95F}",
);

/// Where to cut
pub(crate) enum Pattern {
    Text(String),
    Plain(Plain),
    Regex(Regex),
    /// Patterns for long numbers, in our own code
    Digits(Digits),
    Number,
}

impl Pattern {
    pub fn regex(pattern: &str) -> Result<Self, Error> {
        if let Some(digits) = Digits::new(pattern)? {
            return Ok(Self::Digits(digits));
        }
        if let Some(plain) = Plain::new(pattern) {
            return Ok(Self::Plain(plain));
        }
        regex(pattern).map(Self::Regex)
    }

    /// Punctuation in any language, and all symbols in ASCII
    pub fn punctuation() -> Result<Self, Error> {
        let pattern = format!(r"(?![{NEWER}])[\p{{P}}!-/:-@\[-`{{-~\x{{166D}}\x{{111C9}}]");
        regex(&pattern).map(Self::Regex)
    }

    pub fn find(&self, text: &str, mut each: impl FnMut(Range<usize>)) -> Result<(), Error> {
        match self {
            Self::Text(pattern) => {
                for (start, found) in text.match_indices(pattern.as_str()) {
                    each(start..start + found.len());
                }
            }
            Self::Plain(plain) => plain.find(text, each),
            Self::Regex(regex) => {
                for found in regex.find_iter(text) {
                    each(found?.range());
                }
            }
            Self::Digits(digits) => digits.find(text, each)?,
            Self::Number => {
                for (start, c) in text.char_indices().filter(|(_, c)| c.is_numeric()) {
                    each(start..start + c.len_utf8());
                }
            }
        }
        Ok(())
    }
}

/// Publishers write their patterns for Oniguruma, which Hugging Face uses.
pub(super) fn regex(pattern: &str) -> Result<Regex, Error> {
    RegexBuilder::new(pattern).oniguruma_mode(true).build()
}
