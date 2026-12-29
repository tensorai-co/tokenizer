//! A faster way for most patterns.
//!
//! Nearly all patterns end with `\s+(?!\S)|\s+`: spaces before a word, but the last space
//! belongs to the word. Only this part looks ahead, and that needs a slow engine. Here, a
//! fast one finds all spaces, and the last one is given back afterwards.

use std::ops::Range;

use regex_automata::{Anchored, Input, meta::Regex, util::syntax};

const SPACES: &str = r"|\s+(?!\S)|\s+";

pub(crate) struct Plain {
    /// The second pattern, if there is one, are the spaces.
    regex: Regex,
}

impl Plain {
    /// `None` if the pattern needs the slow engine.
    pub fn new(pattern: &str) -> Option<Self> {
        let start = pattern.strip_suffix(SPACES);
        let patterns = [start.unwrap_or(pattern), r"\s+"];
        // This engine reads both in another way than Oniguruma.
        if keeps_all(patterns[0]) || patterns[0].contains("[:") {
            return None;
        }
        let parsed = syntax::parse(patterns[0]).ok()?;
        let properties = parsed.properties();
        if !properties.look_set().is_empty() || properties.minimum_len() == Some(0) {
            return None;
        }
        let count = if start.is_some() { 2 } else { 1 };
        let regex = Regex::new_many(&patterns[..count]).ok()?;
        Some(Self { regex })
    }

    pub fn find(&self, text: &str, mut each: impl FnMut(Range<usize>)) {
        let mut from = 0;
        while from < text.len() {
            let rest = Input::new(text).range(from..);
            // The next match nearly always starts right here, and trying that is faster.
            let here = self
                .regex
                .search_half(&rest.clone().anchored(Anchored::Yes));
            let (start, mut end, pattern) = match here {
                Some(found) => (from, found.offset(), found.pattern()),
                None => match self.regex.search(&rest) {
                    Some(found) => (found.start(), found.end(), found.pattern()),
                    None => return,
                },
            };
            if pattern.as_usize() == 1 && end < text.len() {
                let last = text[start..end].char_indices().next_back();
                end = match last {
                    Some((at, _)) if at > 0 => start + at,
                    _ => end,
                };
            }
            each(start..end);
            from = end;
        }
    }
}

/// Whether a pattern has a repeat such as `a++`, which never gives anything back
fn keeps_all(pattern: &str) -> bool {
    let mut chars = pattern.chars().peekable();
    let mut brackets = 0_usize;
    let mut after_repeat = false;
    while let Some(char) = chars.next() {
        if after_repeat && char == '+' {
            return true;
        }
        after_repeat = false;
        match char {
            '\\' => {
                chars.next();
                // Such as `\p{L}`
                if chars.peek() == Some(&'{') {
                    chars.by_ref().find(|char| *char == '}');
                }
            }
            '[' => brackets += 1,
            ']' => brackets = brackets.saturating_sub(1),
            '*' | '+' | '?' | '}' => after_repeat = brackets == 0,
            _ => (),
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use proptest::prelude::*;

    use super::{super::pattern::regex, Plain};

    const PATTERNS: [&str; 5] = [
        super::super::GPT2,
        // Qwen
        concat!(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
            r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
        // DeepSeek. Not every character matches.
        concat!(
            r"[!#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+",
            r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
        r"\p{N}{1,3}",
        r" ?[^(\s|[.,!?])]+",
    ];

    static ENGINES: LazyLock<Vec<(fancy_regex::Regex, Plain)>> = LazyLock::new(|| {
        let both = |pattern: &&str| (regex(pattern).unwrap(), Plain::new(pattern).unwrap());
        PATTERNS.iter().map(both).collect()
    });

    proptest! {
        #[test]
        fn finds_the_same_as_the_slow_engine(
            text in "([ \t\r\n\u{3000}\u{85}]{0,4}('LL|'ſ|[a-z1-9狐é.,!\u{301}½]{0,4}|\\PC?)){0,12}",
        ) {
            for (slow, plain) in &*ENGINES {
                let expected = slow.find_iter(&text).map(|found| found.unwrap().range());
                let mut found = Vec::new();
                plain.find(&text, |range| found.push(range));
                prop_assert_eq!(found, expected.collect::<Vec<_>>(), "{}", slow.as_str());
            }
        }
    }

    #[test]
    fn leaves_other_patterns_to_the_slow_engine() {
        for pattern in [
            r"\d(?=a)",
            r"\p{L}++",
            r"a{2}+",
            r"^a",
            r"a\b",
            r"a*",
            r"[[:alpha:]]",
        ] {
            assert!(Plain::new(pattern).is_none(), "{pattern}");
        }
    }
}
