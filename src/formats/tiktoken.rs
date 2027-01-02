//! `tiktoken.model`: one token in each line, as Base64. The file does not say how text is
//! cut into words. Kimi, Qwen4 and Hunyuan have that in Python code, which this library does
//! not run.

use base64::{Engine, engine::general_purpose::STANDARD};

use super::{Draft, Problem, check_id, ranks, settings::Settings};
use crate::{
    added_tokens::AddedToken,
    normalizer::{Change, Normalizer},
};

/// From `tokenization_kimi.py`
const KIMI: &str = concat!(
    r"[\p{Han}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// From `tokenization_qwen4.py`
const QWEN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// From `tokenization_hy.py`
const HUNYUAN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// Hunyuan's control tokens, which come right after the ordinary ones
const HUNYUAN_CONTROL: [&str; 5] = [
    "<|endoftext|>",
    "<|startoftext|>",
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
];

/// `hy.tiktoken`, where the names of the control tokens are also only in the code
pub(super) fn read_hunyuan(bytes: &[u8]) -> Result<Draft, Problem> {
    let tokens = lines(bytes)?;
    let extra = (0..205).map(|number| format!("<|extra_{number}|>"));
    let names = HUNYUAN_CONTROL.map(String::from).into_iter().chain(extra);
    let added = (check_id(tokens.len() as u32)?..).zip(names);
    let added = added.map(|(id, content)| AddedToken {
        id,
        special: true,
        control: true,
        content,
        normalized: false,
        lstrip: false,
        rstrip: false,
    });
    let mut draft = ranks::draft(&tokens, 0, HUNYUAN, added.collect())?;
    draft.normalizer = Normalizer::new(vec![Change::Nfc]);
    Ok(draft)
}

/// The ordinary tokens
fn lines(bytes: &[u8]) -> Result<Vec<Vec<u8>>, Problem> {
    let mut tokens = Vec::new();
    for line in bytes
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
    {
        let wrong = || Problem::Invalid(format!("line {} is damaged", tokens.len() + 1));
        let space = line
            .iter()
            .position(|byte| *byte == b' ')
            .ok_or_else(wrong)?;
        let rank = std::str::from_utf8(line[space..].trim_ascii()).ok();
        if rank.and_then(|rank| rank.parse().ok()) != Some(tokens.len()) {
            return Err(wrong());
        }
        tokens.push(STANDARD.decode(&line[..space]).map_err(|_| wrong())?);
    }
    Ok(tokens)
}

pub(super) fn read(bytes: &[u8], settings: &Settings) -> Result<Draft, Problem> {
    let class = settings.config["auto_map"]["AutoTokenizer"][0]
        .as_str()
        .unwrap_or_default();
    let is_qwen = settings.config["tokenizer_class"] == "Qwen4Tokenizer";
    // How many numbers are reserved for control tokens, after the ordinary ones
    let (reserved, pattern) = if is_qwen {
        (276, QWEN)
    } else if class.ends_with("tokenization_kimi.TikTokenTokenizer") {
        (256, KIMI)
    } else if class.ends_with("tokenization_moonshot.TikTokenTokenizer") {
        (258, KIMI) // Moonlight
    } else {
        return Err(Problem::Unsupported(
            "tiktoken.model from others than Kimi and Qwen".into(),
        ));
    };
    let tokens = lines(bytes)?;
    let count = check_id(tokens.len() as u32)?;
    let mut added: Vec<_> = (count..count + reserved)
        .map(|id| (id, format!("<|reserved_token_{id}|>"), true))
        .collect();
    for token in settings.tokens() {
        let index = token
            .id
            .checked_sub(count)
            .filter(|index| *index < reserved);
        let index = index.ok_or_else(|| {
            Problem::Unsupported(format!(
                "the token {} with the number {}",
                token.content, token.id
            ))
        })?;
        added[index as usize] = (token.id, token.content.to_owned(), token.special);
    }
    let added = added.into_iter().map(|(id, content, special)| AddedToken {
        id,
        special,
        // Qwen has no template in a file, which would tell this.
        control: is_qwen || settings.is_control(&content, special),
        content,
        normalized: false,
        lstrip: false,
        rstrip: false,
    });
    ranks::draft(&tokens, 0, pattern, added.collect())
}
