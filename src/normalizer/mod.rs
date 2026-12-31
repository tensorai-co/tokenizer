//! Changes that are made to a text before it is cut into words.

mod newer;

use std::borrow::Cow;

use regex_automata::meta::Regex;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick, is_nfkc_quick};

#[derive(Default)]
pub(crate) struct Normalizer(Vec<Change>);

pub(crate) enum Change {
    /// One way to write letters such as `é`
    Nfc,
    /// Like NFC, and also simpler characters, such as `1` for `①`
    Nfkc,
    Replace {
        from: String,
        to: String,
    },
    /// The same for everything that a pattern finds
    ReplaceEach {
        from: Regex,
        to: String,
    },
    /// Something at the beginning, unless there is no text
    Prepend(String),
    /// The same, but only where everything begins, not after a control token
    PrependFirst(String),
}

impl Normalizer {
    pub fn new(changes: Vec<Change>) -> Self {
        Self(changes)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// `first` says whether nothing comes before the text.
    pub fn apply<'a>(&self, mut text: Cow<'a, str>, first: bool) -> Cow<'a, str> {
        for change in &self.0 {
            if let Some(changed) = change.apply(&text, first) {
                text = Cow::Owned(changed);
            }
        }
        text
    }
}

impl Change {
    /// `None` if there is nothing to change
    fn apply(&self, text: &str, first: bool) -> Option<String> {
        match self {
            Self::Nfc => {
                let done = text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes;
                (!done).then(|| each_part(text, |part, result| result.extend(part.nfc())))
            }
            Self::Nfkc => {
                let done = text.is_ascii() || is_nfkc_quick(text.chars()) == IsNormalized::Yes;
                (!done).then(|| each_part(text, |part, result| result.extend(part.nfkc())))
            }
            Self::Replace { from, to } => text.contains(from).then(|| text.replace(from, to)),
            Self::ReplaceEach { from, to } => {
                let mut result = String::new();
                let mut done = 0;
                for found in from.find_iter(text) {
                    result.push_str(&text[done..found.start()]);
                    result.push_str(to);
                    done = found.end();
                }
                (done > 0).then(|| result + &text[done..])
            }
            Self::PrependFirst(_) if !first => None,
            Self::Prepend(start) | Self::PrependFirst(start) => {
                (!text.is_empty()).then(|| format!("{start}{text}"))
            }
        }
    }
}

/// Normalizes the text between newer characters.
fn each_part(text: &str, normalize: impl Fn(&str, &mut String)) -> String {
    let mut result = String::with_capacity(text.len());
    let mut done = 0;
    for (at, newer) in text.match_indices(newer::is_newer) {
        normalize(&text[done..at], &mut result);
        result.push_str(newer);
        done = at + newer.len();
    }
    normalize(&text[done..], &mut result);
    result
}
