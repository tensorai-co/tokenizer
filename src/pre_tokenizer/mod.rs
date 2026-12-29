//! Cuts a text into words. Tokens never go across the end of a word.

mod digits;
mod pattern;
mod plain;

use std::{borrow::Cow, ops::Range};

use fancy_regex::Error;

pub(crate) use pattern::{GPT2, Pattern};

use crate::formats::byte_chars;

#[derive(Default)]
pub(crate) struct PreTokenizer {
    pub spaces: Option<Spaces>,
    pub cuts: Vec<Cut>,
    /// These cut the text in which each byte is written as a character.
    pub byte_cuts: Vec<Cut>,
}

/// Writes spaces as another character, usually `▁`.
pub(crate) struct Spaces {
    pub replacement: char,
    pub start: Start,
}

/// Whether a text gets a space at the beginning, if it has none.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Start {
    Always,
    /// Only at the beginning of everything, not after a control token
    First,
    Never,
}

pub(crate) struct Cut {
    pub at: Pattern,
    /// Swaps what matches and what is between the matches.
    pub invert: bool,
    pub behavior: Behavior,
}

/// What happens to a match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Behavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

impl PreTokenizer {
    pub fn words(&self, text: &str, first: bool, mut each: impl FnMut(&[u8])) -> Result<(), Error> {
        let text = match &self.spaces {
            Some(spaces) => spaces.apply(text, first),
            None => Cow::Borrowed(text),
        };
        let mut words: Vec<_> = std::iter::once(0..text.len()).collect();
        for cut in &self.cuts {
            words = cut.all(&text, &words)?;
        }
        for word in words {
            let word = &text[word];
            if self.byte_cuts.is_empty() {
                each(word.as_bytes());
            } else {
                self.cut_bytes(word, &mut each)?;
            }
        }
        Ok(())
    }

    fn cut_bytes(&self, word: &str, each: &mut impl FnMut(&[u8])) -> Result<(), Error> {
        let mut chars = String::with_capacity(word.len() * 2);
        chars.extend(word.bytes().map(byte_chars::to_char));
        let whole = 0..chars.len();
        let mut words = vec![whole];
        for cut in &self.byte_cuts {
            words = cut.all(&chars, &words)?;
        }
        let mut bytes = Vec::new();
        for range in words {
            bytes.clear();
            bytes.extend(chars[range].chars().filter_map(byte_chars::to_byte));
            each(&bytes);
        }
        Ok(())
    }
}

impl Spaces {
    fn apply<'a>(&self, text: &'a str, first: bool) -> Cow<'a, str> {
        let prepend = match self.start {
            Start::Always => true,
            Start::First => first,
            Start::Never => false,
        };
        let prepend = prepend && !text.starts_with([' ', self.replacement]);
        if !prepend && !text.contains(' ') {
            return Cow::Borrowed(text);
        }
        let mut result = String::with_capacity(text.len() * 3 / 2);
        if prepend {
            result.push(self.replacement);
        }
        result.extend(
            text.chars()
                .map(|c| if c == ' ' { self.replacement } else { c }),
        );
        Cow::Owned(result)
    }
}

impl Cut {
    fn all(&self, text: &str, words: &[Range<usize>]) -> Result<Vec<Range<usize>>, Error> {
        let mut result = Words {
            behavior: self.behavior,
            words: Vec::with_capacity(words.len().max(text.len() / 5)),
            offset: 0,
            after_match: false,
            waiting: None,
        };
        for word in words {
            result.offset = word.start;
            result.after_match = false;
            let word = &text[word.clone()];
            let mut done = 0;
            self.at.find(word, |found| {
                if done < found.start {
                    result.add(done..found.start, self.invert);
                }
                done = found.end;
                result.add(found, !self.invert);
            })?;
            if done < word.len() {
                result.add(done..word.len(), self.invert);
            }
            result.end();
        }
        Ok(result.words)
    }
}

struct Words {
    behavior: Behavior,
    words: Vec<Range<usize>>,
    /// Where the part starts that is being cut
    offset: usize,
    after_match: bool,
    /// A match that will be joined with what comes next
    waiting: Option<Range<usize>>,
}

impl Words {
    fn add(&mut self, part: Range<usize>, is_match: bool) {
        if part.is_empty() {
            return;
        }
        let inside = part.start > 0;
        let part = part.start + self.offset..part.end + self.offset;
        let after_match = std::mem::replace(&mut self.after_match, is_match);
        let join = match self.behavior {
            Behavior::Isolated => false,
            Behavior::Removed if is_match => return,
            Behavior::Removed => false,
            Behavior::MergedWithPrevious => inside && is_match && !after_match,
            Behavior::Contiguous => inside && is_match == after_match,
            Behavior::MergedWithNext => {
                let waiting = self.waiting.take();
                if is_match {
                    self.words.extend(waiting);
                    self.waiting = Some(part);
                } else {
                    self.words
                        .push(waiting.map_or(part.start, |waiting| waiting.start)..part.end);
                }
                return;
            }
        };
        match self.words.last_mut() {
            Some(last) if join => last.end = part.end,
            _ => self.words.push(part),
        }
    }

    fn end(&mut self) {
        self.words.extend(self.waiting.take());
    }
}
