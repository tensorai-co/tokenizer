//! `tokenizer.model` from SentencePiece. It is a protobuf file, and only a few of its
//! fields are needed here.

use super::{
    Draft, Problem, check_id, ranks,
    settings::Settings,
    tokenizer_json::{byte_tokens, decode_spaces},
};
use crate::{
    added_tokens::AddedToken,
    decoder::Decoder,
    model::{Alphabet, Bpe, Letters, Model, Unknown, Vocab},
    normalizer::{Change, Normalizer},
    pre_tokenizer::PreTokenizer,
};

struct Piece<'a> {
    text: &'a str,
    score: f32,
    kind: u64,
}

const NORMAL: u64 = 1;
const UNKNOWN: u64 = 2;
const CONTROL: u64 = 3;
const USER_DEFINED: u64 = 4;
const BYTE: u64 = 6;

pub(super) fn read(bytes: &[u8], settings: &Settings) -> Result<Draft, Problem> {
    let mut pieces = Vec::new();
    let mut is_bpe = false;
    let mut start = true;
    let mut squeeze = true;
    let mut rules = false;
    for field in fields(bytes) {
        match field? {
            (1, Value::Bytes(piece)) => pieces.push(Piece::read(piece)?),
            (2, Value::Bytes(trainer)) => {
                for field in fields(trainer) {
                    if let (3, Value::Number(kind)) = field? {
                        is_bpe = kind == 2;
                    }
                }
            }
            (3, Value::Bytes(normalizer)) => {
                for field in fields(normalizer) {
                    match field? {
                        (2, Value::Bytes(map)) => rules = !map.is_empty(),
                        (3, Value::Number(value)) => start = value != 0,
                        (4, Value::Number(value)) => squeeze = value != 0,
                        _ => (),
                    }
                }
            }
            _ => (),
        }
    }
    if pieces.is_empty() {
        return Err(Problem::Invalid("it has no tokens".into()));
    }
    let what = if !is_bpe {
        "a SentencePiece model that does not use BPE"
    } else if rules {
        "a SentencePiece model with its own normalizer"
    } else if squeeze {
        "a SentencePiece model that removes spaces"
    } else {
        ""
    };
    if !what.is_empty() {
        return Err(Problem::Unsupported(what.into()));
    }

    check_id(pieces.len() as u32)?;
    let mut decoder = Decoder::new(start, pieces.len());
    let mut vocab = Vocab::with_capacity(pieces.len());
    let mut byte_vocab = Vocab::default();
    let mut added: Vec<AddedToken> = Vec::new();
    let mut unknown = None;
    let mut buffer = Vec::new();
    for (id, piece) in (0..).zip(&pieces) {
        decode_spaces(piece.text, &mut buffer);
        decoder.insert(id, &buffer, false);
        match piece.kind {
            NORMAL => vocab.insert(piece.text.as_bytes(), id),
            BYTE => byte_vocab.insert(piece.text.as_bytes(), id),
            UNKNOWN => {
                unknown = Some(Unknown { id, fuse: true });
                added.push(token(id, piece.text, true, settings));
            }
            CONTROL => added.push(token(id, piece.text, true, settings)),
            USER_DEFINED => {
                vocab.insert(piece.text.as_bytes(), id);
                let normalized = true;
                let control = settings.is_control_word(piece.text);
                added.push(AddedToken {
                    normalized,
                    control,
                    ..token(id, piece.text, false, settings)
                });
            }
            kind => return Err(Problem::Unsupported(format!("tokens of the type {kind}"))),
        }
    }
    for new in settings.tokens() {
        check_id(new.id)?;
        let new = token(new.id, new.content, new.special, settings);
        match added.iter_mut().find(|token| token.id == new.id) {
            Some(token) if token.content != new.content || new.special => *token = new,
            Some(_) => (),
            None => added.push(new),
        }
    }
    for token in &added {
        decode_spaces(&token.content, &mut buffer);
        decoder.insert(token.id, &buffer, token.special);
        if token.control {
            vocab.remove(token.content.as_bytes());
        }
    }

    // The highest score is joined first.
    let mut ranked: Vec<_> = pieces.iter().filter(|piece| piece.kind == NORMAL).collect();
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut rank = 0;
    let mut last = f32::INFINITY;
    let ranked = ranked.into_iter().map(|piece| {
        rank += u32::from(piece.score != last);
        last = piece.score;
        (rank, piece.text.as_bytes())
    });
    let normal = pieces.iter().filter(|piece| piece.kind == NORMAL);
    let letters = Letters::new(&vocab, normal.map(|piece| piece.text));
    let find = |token: &[u8]| vocab.get(token).or_else(|| letters.get(token));
    let joins = ranks::joins(find, ranked);
    let bytes = (byte_vocab.len() > 0).then(|| byte_tokens(&byte_vocab));
    let alphabet = Alphabet::Chars {
        bytes,
        unknown,
        letters,
    };
    let mut changes = vec![Change::Replace {
        from: " ".into(),
        to: "▁".into(),
    }];
    if start {
        changes.push(Change::PrependFirst("▁".into()));
    }
    Ok(Draft {
        added_tokens: added,
        normalizer: Normalizer::new(changes),
        pre_tokenizer: PreTokenizer::default(),
        model: Model::Bpe(Box::new(Bpe::new(vocab, alphabet, joins, false))),
        decoder,
        prefix: None,
    })
}

fn token(id: u32, content: &str, special: bool, settings: &Settings) -> AddedToken {
    AddedToken {
        id,
        content: content.to_owned(),
        special,
        control: settings.is_control(content, special),
        normalized: false,
        lstrip: false,
        rstrip: false,
    }
}

impl<'a> Piece<'a> {
    fn read(bytes: &'a [u8]) -> Result<Self, Problem> {
        let mut piece = Self {
            text: "",
            score: 0.0,
            kind: NORMAL,
        };
        for field in fields(bytes) {
            match field? {
                (1, Value::Bytes(text)) => {
                    piece.text = std::str::from_utf8(text).map_err(Problem::invalid)?;
                }
                (2, Value::Fixed32(score)) => piece.score = f32::from_bits(score),
                (3, Value::Number(kind)) => piece.kind = kind,
                _ => (),
            }
        }
        Ok(piece)
    }
}

enum Value<'a> {
    Number(u64),
    Fixed32(u32),
    Bytes(&'a [u8]),
    /// Not needed here
    Other,
}

/// The fields of a protobuf message, with their numbers
fn fields(mut bytes: &[u8]) -> impl Iterator<Item = Result<(u64, Value<'_>), Problem>> {
    let mut next = move || {
        let key = number(&mut bytes)?;
        let value = match key & 7 {
            0 => Value::Number(number(&mut bytes)?),
            1 => bytes.split_off(..8).map(|_| Value::Other)?,
            2 => {
                let len = usize::try_from(number(&mut bytes)?).ok()?;
                Value::Bytes(bytes.split_off(..len)?)
            }
            5 => Value::Fixed32(u32::from_le_bytes(bytes.split_off(..4)?.try_into().ok()?)),
            _ => return None,
        };
        Some(((key >> 3, value), bytes.is_empty()))
    };
    let mut done = bytes.is_empty();
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        let field = next();
        done = field.as_ref().is_none_or(|(_, last)| *last);
        let error = || Problem::Invalid("it is not a SentencePiece model".into());
        Some(field.map(|(field, _)| field).ok_or_else(error))
    })
}

/// A number with 7 bits in each byte, lowest first
fn number(bytes: &mut &[u8]) -> Option<u64> {
    let mut number = 0;
    for shift in (0..64).step_by(7) {
        let byte = bytes.split_off_first()?;
        number |= u64::from(byte & 0x7F) << shift;
        if byte & 0x80 == 0 {
            return Some(number);
        }
    }
    None
}
