//! `tekken.json` from Mistral.

use std::borrow::Cow;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde::Deserialize;

use super::{Draft, Problem, check_id, ranks, settings::Settings};
use crate::added_tokens::AddedToken;

#[derive(Deserialize)]
struct File<'a> {
    config: Config,
    #[serde(borrow)]
    vocab: Vec<Token<'a>>,
    #[serde(default)]
    special_tokens: Option<Vec<Special>>,
}

#[derive(Deserialize)]
struct Config {
    pattern: String,
    default_vocab_size: u32,
    default_num_special_tokens: u32,
}

#[derive(Deserialize)]
struct Token<'a> {
    rank: u32,
    #[serde(borrow)]
    token_bytes: Cow<'a, str>,
}

#[derive(Deserialize)]
struct Special {
    rank: u32,
    token_str: String,
}

pub(super) fn read(bytes: &[u8], settings: &Settings) -> Result<Draft, Problem> {
    let File {
        config,
        vocab,
        special_tokens,
    } = serde_json::from_slice(bytes)?;
    let Some(special_tokens) = special_tokens else {
        // The first versions had a list in Mistral's code.
        return Err(Problem::Unsupported(
            "a file without `special_tokens`".into(),
        ));
    };
    // Control tokens have the first numbers. The list can be longer than what is used.
    let first = check_id(config.default_num_special_tokens)?;
    let count = check_id(config.default_vocab_size)?.saturating_sub(first) as usize;
    let mut tokens = Vec::with_capacity(count.min(vocab.len()));
    for (index, token) in vocab.iter().take(count).enumerate() {
        let wrong = || Problem::Invalid(format!("the token {index} is damaged"));
        if token.rank as usize != index {
            return Err(wrong());
        }
        tokens.push(STANDARD.decode(&*token.token_bytes).map_err(|_| wrong())?);
    }
    let mut added: Vec<_> = (0..first).map(|id| format!("<SPECIAL_{id}>")).collect();
    for token in special_tokens {
        let place = added.get_mut(token.rank as usize);
        *place.ok_or_else(|| Problem::Invalid("a control token has a wrong number".into()))? =
            token.token_str;
    }
    let added = (0..).zip(added).map(|(id, content)| AddedToken {
        id,
        special: true,
        control: settings.is_control(&content, true),
        content,
        normalized: false,
        lstrip: false,
        rstrip: false,
    });
    ranks::draft(&tokens, first, &config.pattern, added.collect())
}
