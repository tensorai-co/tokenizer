//! `vocab.json` and `merges.txt`, the format of GPT-2. The files do not say how text is
//! cut into words, so the class in `tokenizer_config.json` has to be known.

use super::{
    Draft, Problem,
    settings::Settings,
    tokenizer_json::{Pair, RawVocab, from_pairs, split},
};
use crate::{normalizer::Change, pre_tokenizer::GPT2};

const QWEN2: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

pub(super) fn read(vocab: &[u8], merges: &[u8], settings: &Settings) -> Result<Draft, Problem> {
    let (normalizer, pattern) = match settings.class() {
        "GPT2Tokenizer" | "GPT2TokenizerFast" => (vec![], GPT2),
        "Qwen2Tokenizer" | "Qwen2TokenizerFast" => (vec![Change::Nfc], QWEN2),
        class => {
            return Err(Problem::Unsupported(format!(
                "vocab.json for the class \"{class}\""
            )));
        }
    };
    let vocab: RawVocab = serde_json::from_slice(vocab)?;
    let merges = std::str::from_utf8(merges).map_err(Problem::invalid)?;
    let lines = merges
        .lines()
        .filter(|line| !line.starts_with("#version") && !line.is_empty());
    let pairs = lines.map(|line| {
        let (left, right) = split(line)
            .ok_or_else(|| Problem::Invalid(format!("merges.txt has the line {line}")))?;
        Ok(Pair(left.into(), right.into()))
    });
    let pairs = pairs.collect::<Result<_, Problem>>()?;
    from_pairs(vocab, pairs, normalizer, pattern, settings)
}
