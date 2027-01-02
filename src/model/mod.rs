//! Builds tokens from the pieces of a word.

mod bpe;
mod unigram;
mod vocab;

pub(crate) use bpe::{Alphabet, Bpe, Letters, NONE, Unknown};
pub(crate) use unigram::Unigram;
pub(crate) use vocab::Vocab;

pub(crate) enum Model {
    Bpe(Box<Bpe>),
    Unigram(Unigram),
}

impl Model {
    pub fn encode(&self, word: &[u8], tokens: &mut Vec<u32>) {
        match self {
            Self::Bpe(bpe) => bpe.encode(word, tokens),
            Self::Unigram(unigram) => unigram.encode(word, tokens),
        }
    }
}
