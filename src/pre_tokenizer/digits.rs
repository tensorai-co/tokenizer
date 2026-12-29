//! Patterns that cut long numbers into groups from the right, such as `1|234|567`.
//!
//! A regular expression has to look at the rest of the number for each group. The time
//! grows with the square of the length, so a long number could block a program. Counting
//! the digits first needs only one pass.

use std::ops::Range;

use fancy_regex::{Error, Regex};

use super::pattern::regex;

/// Trinity and ERNIE 5.5
const BLOCKS: &str = r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}";
/// Cohere's North. Only numbers with no letter after them
const THOUSANDS: &str = r"\d{1,3}(?=(?:\d{3})*\b)";
/// A part of Raon's pattern
const PART: &str = r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))";

pub(crate) struct Digits {
    /// A whole number
    number: Regex,
    group: usize,
    /// No groups if this comes after the number
    not_before: Option<Regex>,
    /// For everything else
    rest: Option<Regex>,
}

impl Digits {
    pub fn new(pattern: &str) -> Result<Option<Self>, Error> {
        let number = |digit: &str| regex(&format!("{digit}+"));
        Ok(Some(match pattern {
            BLOCKS => Self {
                number: number(r"\p{Nd}")?,
                group: 510,
                not_before: None,
                rest: None,
            },
            THOUSANDS => Self {
                number: number(r"\d")?,
                group: 3,
                // What Oniguruma counts as a part of a word: not the two joiners, but
                // the small numbers of Latin-1. Compared for every character.
                not_before: Some(regex(r"\A(?![\x{200C}\x{200D}])[\w²³¹¼½¾]")?),
                rest: None,
            },
            _ if pattern.contains(PART) => Self {
                number: number(r"\p{N}")?,
                group: 3,
                not_before: None,
                rest: Some(regex(pattern)?),
            },
            _ => return Ok(None),
        }))
    }

    pub fn find(&self, text: &str, mut each: impl FnMut(Range<usize>)) -> Result<(), Error> {
        let mut done = 0;
        for number in self.number.find_iter(text) {
            let number = number?.range();
            self.find_rest(text, done..number.start, &mut each)?;
            done = number.end;
            if let Some(not_before) = &self.not_before
                && not_before.is_match(&text[number.end..])?
            {
                continue;
            }
            let digits = &text[number.clone()];
            let count = digits.chars().count();
            let mut start = number.start;
            let mut left = count;
            for (index, _) in digits.char_indices() {
                let at = number.start + index;
                if left.is_multiple_of(self.group) && at > start {
                    each(start..at);
                    start = at;
                }
                left -= 1;
            }
            each(start..number.end);
        }
        self.find_rest(text, done..text.len(), &mut each)
    }

    fn find_rest(
        &self,
        text: &str,
        range: Range<usize>,
        each: &mut impl FnMut(Range<usize>),
    ) -> Result<(), Error> {
        let Some(rest) = &self.rest else {
            return Ok(());
        };
        let mut from = range.start;
        while from < range.end {
            // The whole text, because the pattern looks at what comes next
            match rest.find_from_pos(text, from)? {
                Some(found) if found.start() < range.end && found.end() > from => {
                    from = found.end();
                    each(found.range());
                }
                _ => break,
            }
        }
        Ok(())
    }
}
