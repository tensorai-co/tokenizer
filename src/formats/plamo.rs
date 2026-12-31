//! `tokenizer.jsonl` from Preferred Networks: a line with a text, a score and a type for each
//! token.

use std::fmt;

use fancy_regex::Error as PatternError;
use serde::{
    Deserialize, Deserializer,
    de::{Error as _, IgnoredAny, SeqAccess, Visitor},
};

use super::{Draft, Problem, check_id, settings::Settings, tokenizer_json::byte_tokens};
use crate::{
    added_tokens::AddedToken,
    decoder::Decoder,
    model::{Model, Unigram, Vocab},
    normalizer::Normalizer,
    pre_tokenizer::{Behavior, Cut, Pattern, PreTokenizer},
};

/// Their code calculates with whole numbers.
const DIGITS: f64 = 1e4;
/// The score of an unknown character, in these numbers
const UNKNOWN: f64 = -1e7;

/// Some files have more in each line, which is not about encoding.
struct Line(String, f64, String);

impl<'de> Deserialize<'de> for Line {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        struct Fields;

        impl<'de> Visitor<'de> for Fields {
            type Value = Line;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a list with a text, a score and a type")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut fields: A) -> Result<Line, A::Error> {
                let missing = |at| A::Error::invalid_length(at, &self);
                let text = fields.next_element()?.ok_or_else(|| missing(0))?;
                let score = fields.next_element()?.ok_or_else(|| missing(1))?;
                let kind = fields.next_element()?.ok_or_else(|| missing(2))?;
                while fields.next_element::<IgnoredAny>()?.is_some() {}
                Ok(Line(text, score, kind))
            }
        }

        from.deserialize_seq(Fields)
    }
}

pub(super) fn read(bytes: &[u8], settings: &Settings) -> Result<Draft, Problem> {
    let lines = serde_json::Deserializer::from_slice(bytes).into_iter::<Line>();
    let lines: Vec<_> = lines.collect::<Result<_, _>>()?;
    check_id(lines.len() as u32)?;

    let mut decoder = Decoder::new(false, lines.len());
    let mut vocab = Vocab::with_capacity(lines.len());
    let mut byte_vocab = Vocab::default();
    let mut scores = Vec::with_capacity(lines.len());
    let mut added = Vec::new();
    for (id, Line(text, score, kind)) in (0..).zip(&lines) {
        scores.push((score * DIGITS).round_ties_even());
        match kind.as_str() {
            "NORMAL" => vocab.insert(text.as_bytes(), id),
            "BYTE" => {
                let byte = text.strip_prefix("<0x").and_then(|rest| rest.get(..2));
                let byte = byte.and_then(|digits| u8::from_str_radix(digits, 16).ok());
                let byte = byte.ok_or_else(|| Problem::invalid("a token for a byte is damaged"))?;
                byte_vocab.insert(text.as_bytes(), id);
                decoder.insert(id, &[byte], false);
                continue;
            }
            "CONTROL" | "UNKNOWN" => added.push(AddedToken {
                id,
                content: text.clone(),
                special: true,
                control: true,
                normalized: false,
                lstrip: false,
                rstrip: false,
            }),
            other => return Err(Problem::Unsupported(format!("tokens of the type {other}"))),
        }
        decoder.insert(id, text.as_bytes(), !matches!(kind.as_str(), "NORMAL"));
    }

    let bytes = Some(byte_tokens(&byte_vocab));
    let unigram = Unigram::new(&vocab, &scores, None, bytes).backwards(UNKNOWN);
    Ok(Draft {
        added_tokens: added,
        normalizer: Normalizer::default(),
        pre_tokenizer: PreTokenizer {
            cuts: cuts(settings).map_err(Problem::invalid)?,
            ..PreTokenizer::default()
        },
        model: Model::Unigram(unigram),
        decoder,
        prefix: None,
    })
}

/// Newer files cut a text at both ends of long runs of one character. Without this, the end of
/// a text could change how its beginning is cut.
fn cuts(settings: &Settings) -> Result<Vec<Cut>, PatternError> {
    let least = |name| settings.config[name].as_u64();
    let mut runs = Vec::new();
    if let Some(least) = least("break_around_repeated_chars_threshold") {
        runs.push(format!(r"(.)\1{{{},}}", least.saturating_sub(1)));
    }
    if let Some(least) = least("break_around_consecutive_spaces_threshold") {
        runs.push(format!(" {{{least},}}"));
    }
    if runs.is_empty() {
        return Ok(Vec::new());
    }
    let cut = |pattern: &str| -> Result<_, PatternError> {
        Ok(Cut {
            at: Pattern::regex(pattern)?,
            invert: false,
            behavior: Behavior::Isolated,
        })
    };
    // What looks like a control token is also cut out.
    Ok(vec![
        cut(r"<\|plamo:[^|\s]{0,64}\|>")?,
        cut(&runs.join("|"))?,
    ])
}
