use std::{borrow::Cow, fmt, path::Path, sync::Arc};

use crate::{
    DecodeStream, Error, Result,
    added_tokens::{AddedTokens, Piece, remove_marks},
    decoder::Decoder,
    formats,
    model::Model,
    normalizer::Normalizer,
    pre_tokenizer::PreTokenizer,
};

/// Turns text into the tokens of one model, and back.
///
/// A copy points to the same data, so copying is cheap. Many threads can use one
/// tokenizer at the same time.
#[derive(Clone)]
pub struct Tokenizer(pub(crate) Arc<Parts>);

/// The steps of a tokenizer, in the order in which text goes through them.
pub(crate) struct Parts {
    pub added_tokens: AddedTokens,
    pub normalizer: Normalizer,
    pub pre_tokenizer: PreTokenizer,
    pub model: Model,
    pub decoder: Decoder,
    pub special: SpecialTokens,
}

/// The tokens for the beginning and the end of a text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SpecialTokens {
    /// The token for the beginning, if the model has one.
    pub bos: Option<u32>,
    /// What the model needs before plain text. For most models this is `bos` or nothing.
    /// Chat templates write it themselves.
    pub prefix: Vec<u32>,
    /// All tokens that end an answer. Many models have more than one.
    pub eos: Vec<u32>,
}

impl Tokenizer {
    /// Opens the tokenizer in a model folder. The path can also be one of its files.
    ///
    /// This never uses the network. It takes a moment for large models, so open it
    /// once and share it.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        formats::open(path.as_ref()).map(|parts| Self(Arc::new(parts)))
    }

    /// The tokens of a text, from anybody.
    ///
    /// Control tokens in the text, such as `<|im_end|>`, stay ordinary text. No token
    /// is added for the beginning, see [`special_tokens`](Self::special_tokens).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.run(text, false)
    }

    /// The tokens of a finished prompt, usually from a chat template.
    ///
    /// Here, control tokens count. Text from users and tools has to go through
    /// [`escape`](Self::escape) before it is put into the template. Otherwise, they
    /// can write messages in the name of somebody else.
    pub fn encode_prompt(&self, prompt: &str) -> Result<Vec<u32>> {
        self.run(prompt, true)
    }

    /// Makes a text safe for a chat template.
    ///
    /// Everything in it that looks like a control token gets an invisible mark.
    /// [`encode_prompt`](Self::encode_prompt) reads it as ordinary text and removes
    /// the mark. Most texts have nothing to mark, and are returned as they are.
    pub fn escape<'a>(&self, text: &'a str) -> Cow<'a, str> {
        self.0.added_tokens.escape(text)
    }

    /// The text of some tokens, without those that the model marks as special.
    ///
    /// Bytes that are no valid text become `�`.
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        let mut stream = self.decode_stream();
        let mut text = String::new();
        for token in tokens {
            stream.add(*token, &mut text)?;
        }
        text.push_str(&stream.finish());
        Ok(text)
    }

    /// Like [`decode`](Self::decode), one token at a time.
    pub fn decode_stream(&self) -> DecodeStream {
        DecodeStream::new(self.clone())
    }

    /// The number of a token, such as `<|im_end|>`.
    ///
    /// Ordinary tokens are found by their text as it is, for example `" the"`.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        let id = self.0.added_tokens.id(token);
        id.or_else(|| self.0.decoder.id(token.as_bytes()))
    }

    /// The bytes of a token. They may be only a part of a character.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.0.decoder.bytes(id)
    }

    /// Whether this is a control token, such as `<|im_end|>`. Ordinary text never has one, even if
    /// it looks the same.
    pub fn is_control(&self, id: u32) -> bool {
        self.0.added_tokens.is_control(id)
    }

    /// The tokens for the beginning and the end of a text.
    pub fn special_tokens(&self) -> &SpecialTokens {
        &self.0.special
    }

    /// The highest number of a token, plus one.
    ///
    /// A model can give scores for more tokens than this. Those have no text and must
    /// not be chosen.
    pub fn vocab_size(&self) -> usize {
        self.0.decoder.len()
    }

    fn run(&self, text: &str, control: bool) -> Result<Vec<u32>> {
        let parts = &*self.0;
        let mut tokens = Vec::with_capacity(text.len() / 3);
        for piece in parts.added_tokens.cut(text, control) {
            let range = match piece {
                Piece::Token(id) => {
                    tokens.push(id);
                    continue;
                }
                Piece::Text(range) => range,
            };
            let first = range.start == 0;
            let raw = parts.added_tokens.mark_real(&text[range], control);
            let normal = parts.normalizer.apply(raw, first);
            for piece in parts.added_tokens.cut_normalized(&normal, control) {
                let range = match piece {
                    Piece::Token(id) => {
                        tokens.push(id);
                        continue;
                    }
                    Piece::Text(range) => range,
                };
                let first = first && range.start == 0;
                let mut words = &normal[range];
                let unmarked;
                if control {
                    unmarked = remove_marks(words);
                    words = &unmarked;
                }
                parts
                    .pre_tokenizer
                    .words(words, first, |word| parts.model.encode(word, &mut tokens))
                    .map_err(|error| Error::Pattern(Box::new(error)))?;
            }
        }
        Ok(tokens)
    }
}

impl fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .field("special_tokens", self.special_tokens())
            .finish_non_exhaustive()
    }
}
