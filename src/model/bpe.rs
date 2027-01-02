//! Byte pair encoding: starts with single bytes or characters, and joins two neighbors
//! again and again. A list says which pairs can be joined, and which come first.

use std::{
    cell::RefCell,
    cmp::Reverse,
    collections::BinaryHeap,
    sync::atomic::{AtomicU8, Ordering},
};

use hashbrown::HashMap;

use super::Vocab;

/// Up to this many parts, a simple search for the next pair is the fastest way.
const SHORT: usize = 48;
/// No token
pub(crate) const NONE: u32 = u32::MAX;

pub(crate) struct Bpe {
    vocab: Vocab,
    alphabet: Alphabet,
    joins: HashMap<(u32, u32), Join>,
    /// A word that is in the list is always that one token, even if joining would give
    /// something else.
    whole_words: bool,
    /// What joining gives for the words in the list: not known, the token itself, or
    /// something else
    itself: Vec<AtomicU8>,
    /// The characters that some token has before `▁`. After any other, a text can be cut,
    /// because no token goes across. This makes words out of a text that the file does not
    /// cut. `None` if that does not help.
    before_space: Option<Vec<Vec<u8>>>,
}

/// What a word consists of at first
pub(crate) enum Alphabet {
    /// The token of each byte, or `NONE`
    Bytes {
        tokens: Box<[u32; 256]>,
        unknown: Option<Unknown>,
    },
    /// Characters. If there is no token for one, the tokens of its bytes
    Chars {
        bytes: Option<Box<[u32; 256]>>,
        unknown: Option<Unknown>,
        letters: Letters,
    },
}

/// Characters that have no token, but that are in a longer one. In SentencePiece, they can be
/// joined like all others. Until then, each has a number that is not a token.
#[derive(Default)]
pub(crate) struct Letters(Vocab);

impl Letters {
    pub fn new<'a>(vocab: &Vocab, tokens: impl Iterator<Item = &'a str>) -> Self {
        let mut letters = Vocab::default();
        for char in tokens.flat_map(|token| chars(token.as_bytes())) {
            if vocab.get(char).is_none() && letters.get(char).is_none() {
                letters.insert(char, NONE - 1 - letters.len() as u32);
            }
        }
        Self(letters)
    }

    pub fn get(&self, char: &[u8]) -> Option<u32> {
        self.0.get(char)
    }

    /// The character with this number
    fn char(&self, id: u32) -> Option<&[u8]> {
        let entry = (NONE - 1).checked_sub(id)? as usize;
        (entry < self.0.len()).then(|| self.0.token(entry))
    }
}

/// The token for everything that has no token
#[derive(Clone, Copy)]
pub(crate) struct Unknown {
    pub id: u32,
    /// Several in a row become one
    pub fuse: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Join {
    rank: u32,
    id: u32,
}

const NO_JOIN: Join = Join {
    rank: NONE,
    id: NONE,
};

#[derive(Default)]
struct Scratch {
    parts: Vec<u32>,
    joins: Vec<Join>,
    links: Vec<Link>,
    queue: BinaryHeap<Reverse<(u32, u32, u32)>>,
}

/// A part in a long word. Joined parts are skipped.
struct Link {
    id: u32,
    previous: u32,
    next: u32,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

impl Bpe {
    pub fn new(
        vocab: Vocab,
        alphabet: Alphabet,
        joins: impl IntoIterator<Item = ((u32, u32), (u32, u32))>,
        whole_words: bool,
    ) -> Self {
        let before_space = matches!(alphabet, Alphabet::Chars { .. })
            .then(|| before_space(&vocab))
            .flatten();
        let itself = (0..vocab.len()).map(|_| AtomicU8::new(0)).collect();
        let joins = joins
            .into_iter()
            .map(|(pair, (rank, id))| (pair, Join { rank, id }));
        Self {
            vocab,
            alphabet,
            joins: joins.collect(),
            whole_words,
            itself,
            before_space,
        }
    }

    pub fn encode(&self, mut text: &[u8], tokens: &mut Vec<u32>) {
        SCRATCH.with_borrow_mut(|scratch| {
            if let Some(before) = &self.before_space {
                while let Some(end) = space_to_cut(text, before) {
                    self.word(&text[..end], scratch, tokens);
                    text = &text[end..];
                }
            }
            self.word(text, scratch, tokens);
        });
    }

    fn word(&self, word: &[u8], scratch: &mut Scratch, tokens: &mut Vec<u32>) {
        if word.is_empty() {
            return;
        }
        let entry = self.vocab.find(word);
        if let Some(entry) = entry
            && (self.whole_words || self.itself[entry].load(Ordering::Relaxed) == 1)
        {
            tokens.push(self.vocab.id(entry));
            return;
        }
        scratch.parts.clear();
        self.alphabet.start(&self.vocab, word, &mut scratch.parts);
        if scratch.parts.len() <= SHORT {
            self.join_short(scratch);
        } else {
            self.join_long(scratch);
        }
        self.alphabet.finish(&mut scratch.parts);
        if let Some(entry) = entry {
            let itself = scratch.parts == [self.vocab.id(entry)];
            self.itself[entry].store(if itself { 1 } else { 2 }, Ordering::Relaxed);
        }
        tokens.extend_from_slice(&scratch.parts);
    }

    fn join(&self, left: u32, right: u32) -> Join {
        self.joins.get(&(left, right)).copied().unwrap_or(NO_JOIN)
    }

    fn join_short(&self, Scratch { parts, joins, .. }: &mut Scratch) {
        joins.clear();
        joins.extend(parts.windows(2).map(|pair| self.join(pair[0], pair[1])));
        loop {
            // The first of the best ones
            let Some((at, best)) = joins.iter().enumerate().min_by_key(|(_, join)| join.rank)
            else {
                return;
            };
            if best.rank == NONE {
                return;
            }
            parts[at] = best.id;
            parts.remove(at + 1);
            joins.remove(at);
            if at > 0 {
                joins[at - 1] = self.join(parts[at - 1], parts[at]);
            }
            if at < joins.len() {
                joins[at] = self.join(parts[at], parts[at + 1]);
            }
        }
    }

    /// The same with a sorted queue, so that twice the length takes about twice the time.
    fn join_long(
        &self,
        Scratch {
            parts,
            links,
            queue,
            ..
        }: &mut Scratch,
    ) {
        links.clear();
        links.extend(parts.iter().enumerate().map(|(at, id)| Link {
            id: *id,
            previous: (at as u32).wrapping_sub(1),
            next: at as u32 + 1,
        }));
        let count = parts.len() as u32;
        links[count as usize - 1].next = NONE;
        queue.clear();
        queue.extend(parts.windows(2).enumerate().filter_map(|(at, pair)| {
            let join = self.join(pair[0], pair[1]);
            (join != NO_JOIN).then_some(Reverse((join.rank, at as u32, join.id)))
        }));
        while let Some(Reverse((rank, at, id))) = queue.pop() {
            let left = &links[at as usize];
            // The queue also has pairs that are gone by now.
            if left.id == NONE || left.next == NONE {
                continue;
            }
            let (previous, next) = (left.previous, left.next);
            if self.join(left.id, links[next as usize].id) != (Join { rank, id }) {
                continue;
            }
            let after = links[next as usize].next;
            links[next as usize].id = NONE;
            links[at as usize].id = id;
            links[at as usize].next = after;
            if after != NONE {
                links[after as usize].previous = at;
                let join = self.join(id, links[after as usize].id);
                if join != NO_JOIN {
                    queue.push(Reverse((join.rank, at, join.id)));
                }
            }
            if previous != NONE {
                let join = self.join(links[previous as usize].id, id);
                if join != NO_JOIN {
                    queue.push(Reverse((join.rank, previous, join.id)));
                }
            }
        }
        parts.clear();
        let mut at = 0;
        while at != NONE {
            parts.push(links[at as usize].id);
            at = links[at as usize].next;
        }
    }
}

impl Alphabet {
    fn start(&self, vocab: &Vocab, word: &[u8], parts: &mut Vec<u32>) {
        let mut missing = None;
        match self {
            Self::Bytes { tokens, unknown } => {
                for byte in word {
                    match tokens[*byte as usize] {
                        NONE => unknown
                            .iter()
                            .for_each(|unknown| unknown.add(&mut missing, parts)),
                        id => {
                            parts.extend(missing.take());
                            parts.push(id);
                        }
                    }
                }
            }
            Self::Chars {
                bytes,
                unknown,
                letters,
            } => {
                for char in chars(word) {
                    if let Some(id) = vocab.get(char).or_else(|| letters.get(char)) {
                        parts.extend(missing.take());
                        parts.push(id);
                    } else if let Some(ids) = bytes.as_ref().and_then(|ids| byte_ids(ids, char)) {
                        parts.extend(ids);
                    } else if let Some(unknown) = unknown {
                        unknown.add(&mut missing, parts);
                    }
                }
            }
        }
        parts.extend(missing);
    }

    /// Writes the letters that were not joined like all other characters without a token.
    fn finish(&self, parts: &mut Vec<u32>) {
        let Self::Chars {
            bytes,
            unknown,
            letters,
        } = self
        else {
            return;
        };
        if !parts.iter().any(|id| letters.char(*id).is_some()) {
            return;
        }
        let mut missing = None;
        for id in std::mem::take(parts) {
            let Some(char) = letters.char(id) else {
                match unknown {
                    Some(unknown) if unknown.id == id => unknown.add(&mut missing, parts),
                    _ => {
                        parts.extend(missing.take());
                        parts.push(id);
                    }
                }
                continue;
            };
            if let Some(ids) = bytes.as_ref().and_then(|ids| byte_ids(ids, char)) {
                parts.extend(ids);
            } else if let Some(unknown) = unknown {
                unknown.add(&mut missing, parts);
            }
        }
        parts.extend(missing);
    }
}

impl Unknown {
    fn add(&self, missing: &mut Option<u32>, parts: &mut Vec<u32>) {
        if !self.fuse {
            parts.extend(missing.take());
        }
        *missing = Some(self.id);
    }
}

/// The tokens of these bytes, if there is one for each
pub(super) fn byte_ids<'a>(
    ids: &'a [u32; 256],
    bytes: &'a [u8],
) -> Option<impl Iterator<Item = u32> + 'a> {
    let ids = bytes.iter().map(|byte| ids[*byte as usize]);
    ids.clone().all(|id| id != NONE).then_some(ids)
}

/// The characters of a text, each with all its bytes
fn chars(text: &[u8]) -> impl Iterator<Item = &[u8]> {
    // A new character starts at every byte that does not continue one.
    text.chunk_by(|_, next| next & 0xC0 == 0x80)
}

/// The character that writes spaces
const SPACE: &[u8] = "▁".as_bytes();

/// All characters that a token has before `▁`, if there are only a few
fn before_space(vocab: &Vocab) -> Option<Vec<Vec<u8>>> {
    vocab.get(SPACE)?;
    let mut found: Vec<Vec<u8>> = Vec::new();
    for entry in vocab.entries() {
        let mut token = vocab.token(entry);
        while let Some(at) = space_to_cut(token, &found) {
            found.push(last_char(&token[..at]).to_vec());
            if found.len() > 8 {
                return None;
            }
            token = &token[at..];
        }
    }
    Some(found)
}

/// The first `▁` that comes after a character other than itself and these
fn space_to_cut(text: &[u8], except: &[Vec<u8>]) -> Option<usize> {
    let mut from = 1;
    while let Some(found) = memchr::memmem::find(text.get(from..)?, SPACE) {
        let at = from + found;
        let before = &text[..at];
        if !before.ends_with(SPACE) && !except.iter().any(|char| before.ends_with(char)) {
            return Some(at);
        }
        from = at + SPACE.len();
    }
    None
}

fn last_char(text: &[u8]) -> &[u8] {
    let start = text.iter().rposition(|byte| byte & 0xC0 != 0x80);
    &text[start.unwrap_or(0)..]
}
