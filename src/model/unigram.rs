//! Unigram: every token has a score, and the best way to cut a text has the highest sum.

use super::{Vocab, bpe::byte_ids};

/// How much worse than the worst token an unknown character is
const PENALTY: f64 = 10.0;

pub(crate) struct Unigram {
    /// Sorted by bytes, so that all tokens with the same beginning are neighbors
    tokens: Vec<Token>,
    bytes: Vec<u8>,
    unknown: Option<u32>,
    unknown_score: f64,
    /// The token of each byte, for unknown characters
    byte_tokens: Option<Box<[u32; 256]>>,
    /// See [`backwards`](Self::backwards)
    backwards: bool,
}

struct Token {
    start: usize,
    end: usize,
    id: u32,
    score: f64,
}

/// The best way to get to a place in the text
#[derive(Clone, Copy)]
struct Best {
    score: f64,
    start: usize,
    /// `None` for an unknown character
    id: Option<u32>,
}

impl Unigram {
    pub fn new(
        vocab: &Vocab,
        scores: &[f64],
        unknown: Option<u32>,
        byte_tokens: Option<Box<[u32; 256]>>,
    ) -> Self {
        let mut entries: Vec<_> = vocab.entries().collect();
        entries.sort_unstable_by_key(|entry| vocab.token(*entry));
        let mut bytes = Vec::new();
        let tokens = entries.into_iter().map(|entry| {
            let start = bytes.len();
            bytes.extend_from_slice(vocab.token(entry));
            let id = vocab.id(entry);
            Token {
                start,
                end: bytes.len(),
                id,
                score: scores[id as usize],
            }
        });
        let tokens = tokens.collect();
        let lowest = scores.iter().copied().fold(f64::INFINITY, f64::min);
        Self {
            tokens,
            bytes,
            unknown,
            unknown_score: lowest - PENALTY,
            byte_tokens,
            backwards: false,
        }
    }

    /// Goes through a text from its end to its beginning. This only matters if two ways to cut
    /// it have the same score: then the longest token wins at each place. Every character can
    /// also be an unknown one, with this score.
    pub fn backwards(mut self, unknown_score: f64) -> Self {
        self.backwards = true;
        self.unknown_score = unknown_score;
        self
    }

    pub fn encode(&self, text: &[u8], tokens: &mut Vec<u32>) {
        if self.backwards {
            return self.encode_backwards(text, tokens);
        }
        let mut best: Vec<Option<Best>> = vec![None; text.len() + 1];
        best[0] = Some(Best {
            score: 0.0,
            start: 0,
            id: None,
        });
        let mut start = 0;
        while start < text.len() {
            let char = 1 + text[start + 1..]
                .iter()
                .take_while(|byte| **byte & 0xC0 == 0x80)
                .count();
            let score = best[start].map_or(0.0, |best| best.score);
            let mut offer = |end: usize, new: Best| {
                if best[end].is_none_or(|old| new.score > old.score) {
                    best[end] = Some(new);
                }
            };
            let mut has_char = false;
            self.beginnings(&text[start..], |token| {
                let len = token.end - token.start;
                has_char |= len == char;
                offer(
                    start + len,
                    Best {
                        score: score + token.score,
                        start,
                        id: Some(token.id),
                    },
                );
            });
            if !has_char {
                offer(
                    start + char,
                    Best {
                        score: score + self.unknown_score,
                        start,
                        id: None,
                    },
                );
            }
            start += char;
        }

        // Backwards from the end
        let mut path = Vec::new();
        let mut end = text.len();
        while end > 0 {
            let Some(step) = best[end] else { break };
            path.push((step.start..end, step.id));
            end = step.start;
        }
        let mut path = path.into_iter().rev().peekable();
        while let Some((mut range, id)) = path.next() {
            if let Some(id) = id {
                tokens.push(id);
                continue;
            }
            while let Some((next, _)) = path.next_if(|(_, id)| id.is_none()) {
                range.end = next.end;
            }
            match self
                .byte_tokens
                .as_ref()
                .and_then(|ids| byte_ids(ids, &text[range]))
            {
                Some(ids) => tokens.extend(ids),
                None => tokens.extend(self.unknown),
            }
        }
    }

    fn encode_backwards(&self, text: &[u8], tokens: &mut Vec<u32>) {
        // The best way from each place to the end: its score, and the first token on it
        let mut best = vec![(0.0, 0, None); text.len() + 1];
        let mut end = text.len();
        for start in (0..text.len()).rev() {
            if text[start] & 0xC0 == 0x80 {
                continue; // inside of a character
            }
            let score = |len: usize, own: f64| best[start + len].0 + own;
            let char = end - start;
            let mut first = (score(char, self.unknown_score), char, None);
            self.beginnings(&text[start..], |token| {
                let len = token.end - token.start;
                let score = score(len, token.score);
                if score >= first.0 {
                    first = (score, len, Some(token.id));
                }
            });
            best[start] = first;
            end = start;
        }
        let mut start = 0;
        while start < text.len() {
            let (_, len, id) = best[start];
            let char = &text[start..start + len];
            match (id, &self.byte_tokens) {
                (Some(id), _) => tokens.push(id),
                (None, Some(ids)) => tokens.extend(byte_ids(ids, char).into_iter().flatten()),
                (None, None) => tokens.extend(self.unknown),
            }
            start += len;
        }
    }

    /// All tokens that the text begins with, shortest first
    fn beginnings<'a>(&'a self, text: &[u8], mut each: impl FnMut(&'a Token)) {
        let mut tokens = &self.tokens[..];
        for (at, byte) in text.iter().enumerate() {
            let next = |token: &Token| self.bytes[token.start..token.end].get(at).copied();
            let start = tokens.partition_point(|token| next(token) < Some(*byte));
            let count = tokens[start..].partition_point(|token| next(token) == Some(*byte));
            tokens = &tokens[start..start + count];
            match tokens.first() {
                None => return,
                Some(token) if token.end - token.start == at + 1 => each(token),
                Some(_) => (),
            }
        }
    }
}
