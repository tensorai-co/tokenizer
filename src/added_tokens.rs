//! Tokens that are found in the text before anything else happens to it. Most of
//! them are control tokens, such as `<|im_start|>`.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    ops::Range,
    sync::Arc,
};

use aho_corasick::{AhoCorasick, Input, MatchKind};

use crate::normalizer::Normalizer;

/// `escape` puts this into text that only looks like a control token. Unicode
/// reserves the character for internal use, so it is never a part of real text.
const FAKE: char = '\u{FDD0}';

/// This goes into real control tokens while the text around them is normalized.
/// Otherwise, normalizing could turn harmless text into a control token.
const REAL: char = '\u{FDD1}';

#[derive(Clone, Debug)]
pub(crate) struct AddedToken {
    pub id: u32,
    pub content: String,
    /// `decode` leaves it out.
    pub special: bool,
    /// It separates messages, so users must not be able to write it.
    pub control: bool,
    /// It is searched after the normalizer, not before.
    pub normalized: bool,
    /// It takes the spaces before it away.
    pub lstrip: bool,
    /// It takes the spaces after it away.
    pub rstrip: bool,
}

pub(crate) enum Piece {
    Token(u32),
    Text(Range<usize>),
}

pub(crate) struct AddedTokens {
    ids: HashMap<String, u32>,
    control: HashSet<u32>,
    before: Stage,
    after: Stage,
    /// The tokens of `after` as they are written, before the normalizer.
    written: Set,
    /// Whether `after` expects real control tokens to be marked.
    marks: bool,
}

struct Stage {
    /// Without the control tokens
    plain: Arc<Set>,
    all: Arc<Set>,
}

#[derive(Default)]
struct Set {
    finder: Option<AhoCorasick>,
    tokens: Vec<Found>,
}

#[derive(Clone, Copy)]
struct Found {
    id: u32,
    control: bool,
    lstrip: bool,
    rstrip: bool,
    /// Only one character, so a mark can only follow it.
    single: bool,
}

impl AddedTokens {
    pub fn new(tokens: Vec<AddedToken>, normalizer: &Normalizer) -> Result<Self, String> {
        let (after, before): (Vec<_>, Vec<_>) = tokens.iter().partition(|token| token.normalized);
        let marks = !normalizer.is_empty() && after.iter().any(|token| token.control);
        let normalize = |token: &AddedToken, mark: bool| {
            let mut text = Cow::Borrowed(token.content.as_str());
            if mark && token.control {
                text = Cow::Owned(marked(&token.content, REAL));
            }
            normalizer.apply(text, false).into_owned()
        };
        let written = |token: &AddedToken| token.content.clone();
        Ok(Self {
            before: Stage::new(&before, written, written)?,
            written: if after.iter().any(|token| token.control) {
                Set::new(&after, written)?
            } else {
                Set::default()
            },
            after: Stage::new(
                &after,
                |token| normalize(token, false),
                |token| normalize(token, marks),
            )?,
            marks,
            control: tokens
                .iter()
                .filter(|token| token.control)
                .map(|token| token.id)
                .collect(),
            ids: tokens
                .into_iter()
                .map(|token| (token.content, token.id))
                .collect(),
        })
    }

    pub fn id(&self, token: &str) -> Option<u32> {
        self.ids.get(token).copied()
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.control.contains(&id)
    }

    pub fn cut(&self, text: &str, control: bool) -> Vec<Piece> {
        self.before.set(control).cut(text)
    }

    pub fn cut_normalized(&self, text: &str, control: bool) -> Vec<Piece> {
        self.after.set(control).cut(text)
    }

    pub fn mark_real<'a>(&self, text: &'a str, control: bool) -> Cow<'a, str> {
        if !control || !self.marks {
            return Cow::Borrowed(text);
        }
        let real = self
            .written
            .matches(text)
            .filter(|(_, token)| token.control);
        insert(text, real.map(|(range, _)| range.start).collect(), REAL)
    }

    pub fn escape<'a>(&self, text: &'a str) -> Cow<'a, str> {
        match remove_marks(text) {
            Cow::Borrowed(text) => self.mark_fake(text),
            Cow::Owned(text) => Cow::Owned(self.mark_fake(&text).into_owned()),
        }
    }

    fn mark_fake<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let mut places = Vec::new();
        for set in [&self.before.all, &self.written] {
            set.control_starts(text, &mut places);
        }
        places.sort_unstable();
        places.dedup();
        insert(text, places, FAKE)
    }
}

impl Stage {
    fn new(
        tokens: &[&AddedToken],
        plain: impl Fn(&AddedToken) -> String,
        all: impl Fn(&AddedToken) -> String,
    ) -> Result<Self, String> {
        let mut ordinary = tokens.to_vec();
        ordinary.retain(|token| !token.control);
        let plain = Arc::new(Set::new(&ordinary, plain)?);
        let all = if ordinary.len() == tokens.len() {
            plain.clone()
        } else {
            Arc::new(Set::new(tokens, all)?)
        };
        Ok(Self { plain, all })
    }

    fn set(&self, control: bool) -> &Set {
        if control { &self.all } else { &self.plain }
    }
}

impl Set {
    fn new(
        tokens: &[&AddedToken],
        pattern: impl Fn(&AddedToken) -> String,
    ) -> Result<Self, String> {
        let mut patterns = Vec::new();
        let mut found = Vec::new();
        for token in tokens {
            patterns.push(pattern(token));
            found.push(Found {
                id: token.id,
                control: token.control,
                lstrip: token.lstrip,
                rstrip: token.rstrip,
                single: token.content.chars().nth(1).is_none(),
            });
        }
        if patterns.is_empty() {
            return Ok(Self::default());
        }
        let finder = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(patterns)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            finder: Some(finder),
            tokens: found,
        })
    }

    fn matches<'a>(&'a self, text: &'a str) -> impl Iterator<Item = (Range<usize>, Found)> + 'a {
        let matches = self
            .finder
            .iter()
            .flat_map(move |finder| finder.find_iter(text));
        matches.filter_map(move |found| {
            let token = self.tokens[found.pattern().as_usize()];
            let fake = token.single && text[found.end()..].starts_with(FAKE);
            (!fake).then_some((found.range(), token))
        })
    }

    fn cut(&self, text: &str) -> Vec<Piece> {
        let mut pieces = Vec::new();
        let mut done = 0;
        for (Range { mut start, mut end }, token) in self.matches(text) {
            if token.lstrip {
                start = done.max(text[..start].trim_end().len());
            }
            if token.rstrip {
                end = text.len() - text[end..].trim_start().len();
            }
            if done < start {
                pieces.push(Piece::Text(done..start));
            }
            pieces.push(Piece::Token(token.id));
            done = end;
        }
        if done < text.len() {
            pieces.push(Piece::Text(done..text.len()));
        }
        pieces
    }

    /// Every place where a control token starts, also inside of another one.
    fn control_starts(&self, text: &str, places: &mut Vec<usize>) {
        let Some(finder) = &self.finder else { return };
        let mut from = 0;
        while let Some(found) = finder.find(Input::new(text).range(from..)) {
            if self.tokens[found.pattern().as_usize()].control {
                places.push(found.start());
            }
            from = found.start() + first_len(&text[found.start()..]);
        }
    }
}

pub(crate) fn remove_marks(text: &str) -> Cow<'_, str> {
    if text.contains([FAKE, REAL]) {
        Cow::Owned(text.replace([FAKE, REAL], ""))
    } else {
        Cow::Borrowed(text)
    }
}

/// Puts a mark after the first character at each of these places.
fn insert(text: &str, places: Vec<usize>, mark: char) -> Cow<'_, str> {
    if places.is_empty() {
        return Cow::Borrowed(text);
    }
    let mut result = String::with_capacity(text.len() + places.len() * mark.len_utf8());
    let mut done = 0;
    for place in places {
        let end = place + first_len(&text[place..]);
        result.push_str(&text[done..end]);
        result.push(mark);
        done = end;
    }
    result.push_str(&text[done..]);
    Cow::Owned(result)
}

fn marked(text: &str, mark: char) -> String {
    insert(text, vec![0], mark).into_owned()
}

fn first_len(text: &str) -> usize {
    text.chars().next().map_or(0, char::len_utf8)
}
