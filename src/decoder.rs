//! Turns tokens back into text.

use crate::{Error, Result, Tokenizer};

/// The bytes of all tokens
pub(crate) struct Decoder {
    bytes: Vec<u8>,
    /// Where the bytes of each token are. There can be numbers without a token.
    tokens: Vec<Option<(u32, u32)>>,
    special: Vec<bool>,
    /// The first space of a text is not part of it.
    strip_start: bool,
}

impl Decoder {
    pub fn new(strip_start: bool, count: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(count * 7),
            tokens: Vec::with_capacity(count),
            special: Vec::new(),
            strip_start,
        }
    }

    pub fn insert(&mut self, id: u32, token: &[u8], special: bool) {
        let id = id as usize;
        if id >= self.tokens.len() {
            self.tokens.resize(id + 1, None);
        }
        let start = self.bytes.len() as u32;
        self.bytes.extend_from_slice(token);
        self.tokens[id] = Some((start, self.bytes.len() as u32));
        if special {
            self.special
                .resize(self.tokens.len().max(self.special.len()), false);
            self.special[id] = true;
        }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        let (start, end) = self.tokens.get(id as usize).copied().flatten()?;
        Some(&self.bytes[start as usize..end as usize])
    }

    /// Looks at all tokens, because nobody needs this often.
    pub fn id(&self, token: &[u8]) -> Option<u32> {
        (0..self.tokens.len() as u32).find(|id| self.bytes(*id) == Some(token))
    }

    fn is_special(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }
}

/// Turns tokens into text, one at a time.
///
/// It keeps the tokenizer alive, so it can be stored next to a request.
#[derive(Clone, Debug)]
pub struct DecodeStream {
    tokenizer: Tokenizer,
    /// The first bytes of a character that is not complete yet
    waiting: Vec<u8>,
    at_start: bool,
}

impl DecodeStream {
    pub(crate) fn new(tokenizer: Tokenizer) -> Self {
        let at_start = tokenizer.0.decoder.strip_start;
        Self {
            tokenizer,
            waiting: Vec::new(),
            at_start,
        }
    }

    /// Adds a token, and returns the text that is complete now.
    ///
    /// A character can need several tokens. Until the last one, this returns `None`. It
    /// also does for special tokens, which have no text.
    pub fn push(&mut self, token: u32) -> Result<Option<String>> {
        let mut text = String::new();
        self.add(token, &mut text)?;
        Ok((!text.is_empty()).then_some(text))
    }

    /// The end. If the last character is not complete, it becomes `�`.
    pub fn finish(self) -> String {
        String::from_utf8_lossy(&self.waiting).into_owned()
    }

    pub(crate) fn add(&mut self, token: u32, text: &mut String) -> Result<()> {
        let decoder = &self.tokenizer.0.decoder;
        let mut bytes = decoder.bytes(token).ok_or(Error::Token(token))?;
        if decoder.is_special(token) || bytes.is_empty() {
            return Ok(());
        }
        if std::mem::take(&mut self.at_start) {
            bytes = bytes.strip_prefix(b" ").unwrap_or(bytes);
        }
        if self.waiting.is_empty() {
            let kept = complete(bytes, text);
            self.waiting.extend_from_slice(&bytes[kept..]);
        } else {
            self.waiting.extend_from_slice(bytes);
            let kept = complete(&self.waiting, text);
            self.waiting.drain(..kept);
        }
        Ok(())
    }
}

/// Adds all complete characters to the text, and returns how many bytes that were.
fn complete(bytes: &[u8], text: &mut String) -> usize {
    let mut done = 0;
    for chunk in bytes.utf8_chunks() {
        text.push_str(chunk.valid());
        done += chunk.valid().len();
        let wrong = chunk.invalid();
        if !wrong.is_empty() {
            // At the end, it may only be too short.
            let end = done + wrong.len() == bytes.len();
            if end && std::str::from_utf8(wrong).is_err_and(|error| error.error_len().is_none()) {
                return done;
            }
            text.push(char::REPLACEMENT_CHARACTER);
            done += wrong.len();
        }
    }
    done
}
