//! Lists that only have tokens and their order, as in `tiktoken`. Two neighbors can be
//! joined if the result is a token.

use super::{Draft, Problem};
use crate::{
    added_tokens::AddedToken,
    decoder::Decoder,
    model::{Alphabet, Bpe, Model, NONE, Vocab},
    normalizer::Normalizer,
    pre_tokenizer::{Behavior, Cut, Pattern, PreTokenizer},
};

/// A token's place in the list is its rank. `first` is the number of the first one.
pub(super) fn draft(
    tokens: &[Vec<u8>],
    first: u32,
    pattern: &str,
    added_tokens: Vec<AddedToken>,
) -> Result<Draft, Problem> {
    let mut vocab = Vocab::with_capacity(tokens.len());
    let mut decoder = Decoder::new(false, tokens.len() + added_tokens.len());
    for (id, token) in (first..).zip(tokens) {
        vocab.insert(token, id);
        decoder.insert(id, token, false);
    }
    for token in &added_tokens {
        decoder.insert(token.id, token.content.as_bytes(), token.special);
    }
    let bytes = Box::new(std::array::from_fn(|byte| {
        vocab.get(&[byte as u8]).unwrap_or(NONE)
    }));
    if bytes.contains(&NONE) {
        return Err(Problem::Invalid("not every byte has a token".into()));
    }
    let ranked = (0..).zip(tokens.iter().map(Vec::as_slice));
    let joins = joins(|token| vocab.get(token), ranked);
    let at = Pattern::regex(pattern);
    let at = at.map_err(|error| Problem::Unsupported(format!("the pattern {pattern}: {error}")))?;
    let cut = Cut {
        at,
        invert: false,
        behavior: Behavior::Isolated,
    };
    let alphabet = Alphabet::Bytes {
        tokens: bytes,
        unknown: None,
    };
    Ok(Draft {
        added_tokens,
        normalizer: Normalizer::default(),
        pre_tokenizer: PreTokenizer {
            cuts: vec![cut],
            ..Default::default()
        },
        model: Model::Bpe(Box::new(Bpe::new(vocab, alphabet, joins, true))),
        decoder,
        prefix: None,
    })
}

type Join = ((u32, u32), (u32, u32));

/// Every way to build each token from two others
pub(super) fn joins<'a>(
    find: impl Fn(&[u8]) -> Option<u32>,
    tokens: impl Iterator<Item = (u32, &'a [u8])>,
) -> Vec<Join> {
    let mut joins = Vec::new();
    for (rank, token) in tokens {
        let Some(id) = find(token) else { continue };
        for middle in 1..token.len() {
            let (left, right) = token.split_at(middle);
            if let (Some(left), Some(right)) = (find(left), find(right)) {
                joins.push(((left, right), (rank, id)));
            }
        }
    }
    joins
}
