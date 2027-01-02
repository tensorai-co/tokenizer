//! `tokenizer.json` from Hugging Face. It describes all steps.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt,
};

use serde::{
    Deserialize, Deserializer,
    de::{MapAccess, SeqAccess, Visitor},
};
use serde_json::Value;

use super::{
    Draft, Problem, byte_chars, check_id,
    settings::{ConfigToken, Settings},
};
use crate::{
    added_tokens::AddedToken,
    decoder::Decoder,
    model::{Alphabet, Bpe, Letters, Model, NONE, Unigram, Unknown, Vocab},
    normalizer::{Change, Normalizer},
    pre_tokenizer::{Behavior, Cut, GPT2, Pattern, PreTokenizer, Spaces, Start},
};

#[derive(Deserialize)]
struct File<'a> {
    #[serde(borrow, default)]
    added_tokens: Vec<Added<'a>>,
    #[serde(default)]
    normalizer: Value,
    #[serde(default)]
    pre_tokenizer: Value,
    #[serde(default)]
    post_processor: Value,
    #[serde(default)]
    decoder: Value,
    #[serde(borrow)]
    model: RawModel<'a>,
}

#[derive(Deserialize)]
struct Added<'a> {
    #[serde(borrow)]
    content: Text<'a>,
    #[serde(default)]
    single_word: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    normalized: bool,
    #[serde(default)]
    special: bool,
}

#[derive(Deserialize)]
pub(super) struct RawModel<'a> {
    #[serde(borrow, default, rename = "type")]
    kind: Option<Text<'a>>,
    #[serde(borrow)]
    pub vocab: RawVocab<'a>,
    #[serde(borrow, default)]
    pub merges: Vec<Pair<'a>>,
    #[serde(borrow, default)]
    unk_token: Option<Text<'a>>,
    #[serde(default)]
    unk_id: Option<u32>,
    #[serde(default)]
    dropout: Option<f64>,
    #[serde(borrow, default)]
    continuing_subword_prefix: Option<Text<'a>>,
    #[serde(borrow, default)]
    end_of_word_suffix: Option<Text<'a>>,
    #[serde(default)]
    fuse_unk: Option<bool>,
    #[serde(default)]
    byte_fallback: Option<bool>,
    #[serde(default)]
    ignore_merges: Option<bool>,
}

/// Text that is not copied if it is in the file as it is
pub(super) struct Text<'a>(pub Cow<'a, str>);

pub(super) enum RawVocab<'a> {
    Ids(Vec<(Text<'a>, u32)>),
    /// The place in the list is the number.
    Scores(Vec<(Text<'a>, f64)>),
}

pub(super) struct Pair<'a>(pub Cow<'a, str>, pub Cow<'a, str>);

/// How the file writes bytes and spaces
#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    /// Each byte is a character.
    Bytes,
    /// `▁` is a space, and `<0x0A>` a byte.
    Spaces,
}

pub(super) fn read(bytes: &[u8], settings: &Settings) -> Result<Draft, Problem> {
    let mut file: File = serde_json::from_slice(bytes)?;
    // A few models have some of their tokens only in `tokenizer_config.json`.
    let known: HashSet<&str> = file.added_tokens.iter().map(|a| &*a.content.0).collect();
    let mut others: Vec<_> = settings
        .tokens()
        .filter(|token| !known.contains(token.content))
        .collect();
    others.sort_by_key(|token| token.id);
    file.added_tokens.extend(others.iter().map(Added::new));
    let normalizer = normalizer(&file.normalizer)?;
    let (pre_tokenizer, style) = pre_tokenizer(&file.pre_tokenizer)?;
    let strip_start = decoder(&file.decoder, style)?;
    let draft = draft(
        file.added_tokens,
        normalizer,
        pre_tokenizer,
        style,
        strip_start,
        file.model,
        settings,
    )?;
    Ok(Draft {
        prefix: Some(prefix(&file.post_processor)),
        ..draft
    })
}

impl<'a> Added<'a> {
    fn new(token: &ConfigToken<'a>) -> Self {
        Self {
            content: Text(token.content.into()),
            single_word: false,
            lstrip: false,
            rstrip: false,
            normalized: false,
            special: token.special,
        }
    }
}

/// The older pair of files, `vocab.json` and `merges.txt`, has the same content.
pub(super) fn from_pairs(
    vocab: RawVocab,
    merges: Vec<Pair>,
    normalizer: Vec<Change>,
    pattern: &str,
    settings: &Settings,
) -> Result<Draft, Problem> {
    let mut tokens: Vec<_> = settings.tokens().collect();
    tokens.sort_by_key(|token| token.id);
    let added = tokens.iter().map(Added::new);
    let cut = Cut {
        at: regex(pattern)?,
        invert: false,
        behavior: Behavior::Isolated,
    };
    let pre_tokenizer = PreTokenizer {
        cuts: vec![cut],
        ..Default::default()
    };
    let model = RawModel {
        kind: None,
        vocab,
        merges,
        unk_token: None,
        unk_id: None,
        dropout: None,
        continuing_subword_prefix: None,
        end_of_word_suffix: None,
        fuse_unk: None,
        byte_fallback: None,
        ignore_merges: None,
    };
    let normalizer = Normalizer::new(normalizer);
    draft(
        added.collect(),
        normalizer,
        pre_tokenizer,
        Style::Bytes,
        false,
        model,
        settings,
    )
}

fn draft(
    added: Vec<Added>,
    normalizer: Normalizer,
    pre_tokenizer: PreTokenizer,
    style: Style,
    strip_start: bool,
    model: RawModel,
    settings: &Settings,
) -> Result<Draft, Problem> {
    model.check()?;
    let mut decoder = Decoder::new(strip_start, model.vocab.len());
    let mut vocab = Vocab::with_capacity(model.vocab.len());
    // The numbers of tokens that are needed by their name later
    let mut named: HashMap<&str, Option<u32>> = HashMap::new();
    let unknown = model.unk_token.as_ref().map(|token| &*token.0);
    named.extend(added.iter().map(|token| (&*token.content.0, None)));
    named.extend(unknown.map(|token| (token, None)));
    let mut buffer = Vec::new();
    model.vocab.each(|token, id| {
        let id = check_id(id)?;
        if let Some(named) = named.get_mut(token) {
            *named = Some(id);
        }
        if style.encoded(token, &mut buffer) {
            vocab.insert(&buffer, id);
        }
        style.decoded(token, &mut buffer);
        decoder.insert(id, &buffer, false);
        Ok(())
    })?;

    // As in Hugging Face's library, the numbers in the file do not count.
    let mut next = model.vocab.len() as u32;
    let mut added_tokens = Vec::with_capacity(added.len());
    for token in &added {
        let content = &*token.content.0;
        if token.single_word {
            return Err(Problem::Unsupported(format!(
                "`single_word` for the token {content}"
            )));
        }
        if content.is_empty() {
            continue;
        }
        let known = named.get(content).copied().flatten();
        let id = known.unwrap_or(next);
        if known.is_none() {
            next += 1;
            // Some files have a token twice.
            named.insert(content, Some(id));
        }
        match style {
            // The bytes of a new token are written as they are.
            Style::Bytes if known.is_none() => {
                decoder.insert(id, content.as_bytes(), token.special);
            }
            _ => {
                style.decoded(content, &mut buffer);
                decoder.insert(id, &buffer, token.special);
            }
        }
        added_tokens.push(AddedToken {
            id,
            special: token.special,
            control: settings.is_control(content, token.special),
            content: content.to_owned(),
            normalized: token.normalized,
            lstrip: token.lstrip,
            rstrip: token.rstrip,
        });
    }

    let unknown = match (unknown, model.unk_id) {
        (Some(token), _) => {
            let id = named.get(token).copied().flatten();
            // It is not needed if there is a token for every byte.
            if id.is_none() && !every_byte(&model, &vocab, style) {
                let message = format!("the token {token} is missing");
                return Err(Problem::Invalid(message));
            }
            id
        }
        (None, id) => id,
    };
    let scores = match &model.vocab {
        RawVocab::Scores(scores) => Some(scores.iter().map(|(_, score)| *score).collect()),
        RawVocab::Ids(_) => None,
    };
    let model = match scores {
        Some(scores) => unigram(&model, vocab, scores, unknown, &added_tokens),
        None => bpe(&model, vocab, style, unknown, &added_tokens)?,
    };
    Ok(Draft {
        added_tokens,
        normalizer,
        pre_tokenizer,
        model,
        decoder,
        prefix: None,
    })
}

fn bpe(
    model: &RawModel,
    mut vocab: Vocab,
    style: Style,
    unknown: Option<u32>,
    added: &[AddedToken],
) -> Result<Model, Problem> {
    let fallback = model.byte_fallback.unwrap_or(false);
    let unknown = unknown.map(|id| Unknown {
        id,
        fuse: model.fuse_unk.unwrap_or(false),
    });
    let alphabet = match style {
        Style::Bytes => {
            let tokens = Box::new(std::array::from_fn(|byte| {
                vocab.get(&[byte as u8]).unwrap_or(NONE)
            }));
            let bytes = fallback.then(|| byte_tokens(&vocab));
            if tokens.contains(&NONE) && bytes.is_some_and(|bytes| *bytes != [NONE; 256]) {
                let what = "`byte_fallback` with two ways to write bytes";
                return Err(Problem::Unsupported(what.into()));
            }
            Alphabet::Bytes { tokens, unknown }
        }
        Style::Spaces => Alphabet::Chars {
            bytes: fallback.then(|| byte_tokens(&vocab)),
            unknown,
            letters: Letters::default(),
        },
    };
    let mut joins = Vec::with_capacity(model.merges.len());
    let mut buffer = Vec::new();
    let mut whole = Vec::new();
    for (rank, Pair(left, right)) in model.merges.iter().enumerate() {
        whole.clear();
        let mut id = |token: &str, whole: &mut Vec<u8>| {
            let known = style.encoded(token, &mut buffer);
            whole.extend_from_slice(&buffer);
            known.then(|| vocab.get(&buffer)).flatten()
        };
        let pair = (id(left, &mut whole), id(right, &mut whole));
        let (Some(left_id), Some(right_id), Some(id)) = (pair.0, pair.1, vocab.get(&whole)) else {
            let message = format!("the tokens of the pair {left} {right} are missing");
            return Err(Problem::Invalid(message));
        };
        joins.push(((left_id, right_id), (rank as u32, id)));
    }
    let removed = remove_control(&mut vocab, style, added);
    joins.retain(|(_, (_, id))| !removed.contains(id));
    let whole_words = model.ignore_merges.unwrap_or(false);
    Ok(Model::Bpe(Box::new(Bpe::new(
        vocab,
        alphabet,
        joins,
        whole_words,
    ))))
}

fn unigram(
    model: &RawModel,
    mut vocab: Vocab,
    scores: Vec<f64>,
    unknown: Option<u32>,
    added: &[AddedToken],
) -> Model {
    let bytes = model
        .byte_fallback
        .unwrap_or(false)
        .then(|| byte_tokens(&vocab));
    remove_control(&mut vocab, Style::Spaces, added);
    Model::Unigram(Unigram::new(&vocab, &scores, unknown, bytes))
}

/// Ordinary text must not become a control token, whatever the list of tokens says.
fn remove_control(vocab: &mut Vocab, style: Style, added: &[AddedToken]) -> Vec<u32> {
    let mut removed = Vec::new();
    let mut buffer = Vec::new();
    for token in added {
        // Some files also mark ordinary words as special.
        let looks = token.content.contains(['<', '[', '｜']) && token.content.chars().count() > 1;
        if token.control && looks && style.encoded(&token.content, &mut buffer) {
            vocab.remove(&buffer);
            removed.push(token.id);
        }
    }
    removed
}

fn every_byte(model: &RawModel, vocab: &Vocab, style: Style) -> bool {
    match style {
        // These bytes are never a part of valid text.
        Style::Bytes => (0..=255_u8)
            .filter(|byte| !matches!(byte, 0xC0 | 0xC1 | 0xF5..))
            .all(|byte| vocab.get(&[byte]).is_some()),
        Style::Spaces => model.byte_fallback == Some(true) && !byte_tokens(vocab).contains(&NONE),
    }
}

/// The tokens for single bytes, such as `<0x0A>`
pub(super) fn byte_tokens(vocab: &Vocab) -> Box<[u32; 256]> {
    Box::new(std::array::from_fn(|byte| {
        vocab
            .get(format!("<0x{byte:02X}>").as_bytes())
            .unwrap_or(NONE)
    }))
}

impl Style {
    /// The bytes that a text has to have to become this token. `false` if none can.
    fn encoded(self, token: &str, bytes: &mut Vec<u8>) -> bool {
        match self {
            Self::Bytes => byte_chars::decode(token, bytes),
            Self::Spaces => {
                bytes.clear();
                bytes.extend_from_slice(token.as_bytes());
                true
            }
        }
    }

    /// The bytes that this token stands for
    fn decoded(self, token: &str, bytes: &mut Vec<u8>) {
        match self {
            Self::Bytes => {
                if !byte_chars::decode(token, bytes) {
                    bytes.clear();
                    bytes.extend_from_slice(token.as_bytes());
                }
            }
            Self::Spaces => decode_spaces(token, bytes),
        }
    }
}

pub(super) fn decode_spaces(token: &str, bytes: &mut Vec<u8>) {
    bytes.clear();
    let byte = token
        .strip_prefix("<0x")
        .and_then(|rest| rest.strip_suffix('>'));
    match byte
        .filter(|hex| hex.len() == 2)
        .map(|hex| u8::from_str_radix(hex, 16))
    {
        Some(Ok(byte)) => bytes.push(byte),
        _ => bytes.extend(token.replace('▁', " ").bytes()),
    }
}

impl RawModel<'_> {
    fn check(&self) -> Result<(), Problem> {
        let kind = self.kind.as_ref().map(|kind| &*kind.0);
        let right = match self.vocab {
            RawVocab::Ids(_) => matches!(kind, Some("BPE") | None),
            RawVocab::Scores(_) => matches!(kind, Some("Unigram") | None),
        };
        let affix = [&self.continuing_subword_prefix, &self.end_of_word_suffix];
        let what = if !right {
            format!("a model of type {}", kind.unwrap_or("?"))
        } else if self.dropout.is_some_and(|dropout| dropout != 0.0) {
            "`dropout`".into()
        } else if affix.into_iter().flatten().any(|affix| !affix.0.is_empty()) {
            "a prefix or suffix for parts of words".into()
        } else {
            return Ok(());
        };
        Err(Problem::Unsupported(what))
    }
}

fn normalizer(value: &Value) -> Result<Normalizer, Problem> {
    let mut changes = Vec::new();
    for step in steps(value, "normalizers") {
        changes.push(match kind(step) {
            "NFC" => Change::Nfc,
            "NFKC" => Change::Nfkc,
            "Prepend" => Change::Prepend(text(&step["prepend"])?.into()),
            "Replace" => {
                let to = step["content"].as_str();
                let to = to.ok_or_else(|| unsupported("normalizer", step))?.into();
                let pattern = step["pattern"]["Regex"].as_str();
                // A line that no other line comes before: the beginning
                if pattern == Some(r"(?<!\n)^") {
                    Change::Prepend(to)
                } else if let Some(pattern) = pattern {
                    let from = regex_automata::meta::Regex::new(pattern);
                    let from = from.map_err(|_| unsupported("normalizer", step))?;
                    Change::ReplaceEach { from, to }
                } else {
                    let from = text(&step["pattern"]["String"])?.into();
                    Change::Replace { from, to }
                }
            }
            // Some files have it with everything turned off.
            "BertNormalizer" => {
                let settings = step.as_object().into_iter().flatten();
                if settings
                    .clone()
                    .any(|(_, value)| value.as_bool() == Some(true))
                {
                    return Err(unsupported("normalizer", step));
                }
                continue;
            }
            _ => return Err(unsupported("normalizer", step)),
        });
    }
    Ok(Normalizer::new(changes))
}

fn pre_tokenizer(value: &Value) -> Result<(PreTokenizer, Style), Problem> {
    let mut result = PreTokenizer::default();
    let mut style = Style::Spaces;
    for (index, step) in steps(value, "pretokenizers").into_iter().enumerate() {
        let mut cut = None;
        let isolated = |at| {
            Some(Cut {
                at,
                invert: false,
                behavior: Behavior::Isolated,
            })
        };
        match kind(step) {
            "Split" => {
                let at = match (&step["pattern"]["String"], &step["pattern"]["Regex"]) {
                    (Value::String(text), _) if !text.is_empty() => Pattern::Text(text.clone()),
                    (_, Value::String(pattern)) => regex(pattern)?,
                    _ => return Err(unsupported("pre-tokenizer", step)),
                };
                let invert = step["invert"].as_bool().unwrap_or(false);
                cut = Some(Cut {
                    at,
                    invert,
                    behavior: behavior(step)?,
                });
            }
            "Digits" => {
                let single = step["individual_digits"].as_bool().unwrap_or(false);
                let behavior = if single {
                    Behavior::Isolated
                } else {
                    Behavior::Contiguous
                };
                cut = Some(Cut {
                    at: Pattern::Number,
                    invert: false,
                    behavior,
                });
            }
            "Punctuation" => {
                let at = Pattern::punctuation().map_err(Problem::invalid)?;
                cut = Some(Cut {
                    at,
                    invert: false,
                    behavior: behavior(step)?,
                });
            }
            "ByteLevel" if style == Style::Spaces => {
                if step["add_prefix_space"].as_bool().unwrap_or(true) {
                    return Err(unsupported("pre-tokenizer", step));
                }
                if step["use_regex"].as_bool().unwrap_or(true) {
                    result.cuts.extend(isolated(regex(GPT2)?));
                }
                style = Style::Bytes;
            }
            // It changes the text, so it can only be the first step.
            "Metaspace" if index == 0 => {
                let replacement = text(&step["replacement"])?;
                let start = match (&step["prepend_scheme"], &step["add_prefix_space"]) {
                    (Value::String(scheme), _) if scheme == "always" => Start::Always,
                    (Value::String(scheme), _) if scheme == "first" => Start::First,
                    (Value::String(scheme), _) if scheme == "never" => Start::Never,
                    (Value::Null, Value::Bool(false)) => Start::Never,
                    (Value::Null, _) => Start::Always,
                    _ => return Err(unsupported("pre-tokenizer", step)),
                };
                if replacement != "▁" {
                    return Err(unsupported("pre-tokenizer", step));
                }
                result.spaces = Some(Spaces {
                    replacement: '▁',
                    start,
                });
                if step["split"].as_bool().unwrap_or(true) {
                    let at = Pattern::Text(replacement.into());
                    let behavior = Behavior::MergedWithNext;
                    cut = Some(Cut {
                        at,
                        invert: false,
                        behavior,
                    });
                }
            }
            _ => return Err(unsupported("pre-tokenizer", step)),
        }
        match style {
            Style::Spaces => result.cuts.extend(cut),
            Style::Bytes => result.byte_cuts.extend(cut),
        }
    }
    if style == Style::Bytes && result.spaces.is_some() {
        return Err(Problem::Unsupported(
            "the pre-tokenizers Metaspace and ByteLevel".into(),
        ));
    }
    Ok((result, style))
}

fn behavior(step: &Value) -> Result<Behavior, Problem> {
    Ok(match step["behavior"].as_str() {
        Some("Removed") => Behavior::Removed,
        Some("Isolated") => Behavior::Isolated,
        Some("MergedWithPrevious") => Behavior::MergedWithPrevious,
        Some("MergedWithNext") => Behavior::MergedWithNext,
        Some("Contiguous") => Behavior::Contiguous,
        _ => return Err(unsupported("pre-tokenizer", step)),
    })
}

/// The special tokens that the file wants before a text
fn prefix(value: &Value) -> Vec<u32> {
    let mut prefix = Vec::new();
    for step in steps(value, "processors") {
        // `BertProcessing` and others are not used by language models.
        let pieces = step["single"].as_array().into_iter().flatten();
        for piece in pieces.map_while(|piece| piece["SpecialToken"]["id"].as_str()) {
            let ids = step["special_tokens"][piece]["ids"].as_array();
            let ids = ids.into_iter().flatten().filter_map(Value::as_u64);
            prefix.extend(ids.filter_map(|id| u32::try_from(id).ok()));
        }
    }
    prefix
}

/// Checks the decoder. `true` if the first space of a text is not part of it.
fn decoder(value: &Value, style: Style) -> Result<bool, Problem> {
    let mut strip_start = false;
    for step in steps(value, "decoders") {
        let pattern = step["pattern"]["Regex"].as_str();
        match (kind(step), style) {
            ("ByteLevel", Style::Bytes) => (),
            ("Replace", Style::Spaces)
                if (step["pattern"]["String"] == "▁" || pattern == Some("▁"))
                    && step["content"] == " " => {}
            // The first space, in the same way as in the normalizer
            ("Replace", Style::Spaces)
                if pattern == Some(r"(?<!\n)^ ") && step["content"] == "" =>
            {
                strip_start = true;
            }
            ("ByteFallback" | "Fuse", Style::Spaces) => (),
            ("Strip", Style::Spaces)
                if step["content"] == " " && step["start"] == 1 && step["stop"] == 0 =>
            {
                strip_start = true;
            }
            ("Metaspace", Style::Spaces) if step["replacement"] == "▁" => {
                strip_start = step["prepend_scheme"] != "never";
            }
            _ => return Err(unsupported("decoder", step)),
        }
    }
    if value.is_null() {
        return Err(Problem::Unsupported("a file without a decoder".into()));
    }
    Ok(strip_start)
}

/// The steps in a sequence, or the only one
fn steps<'a>(value: &'a Value, name: &str) -> Vec<&'a Value> {
    match value {
        Value::Null => Vec::new(),
        _ if kind(value) == "Sequence" => {
            let inner = value[name].as_array().into_iter().flatten();
            inner.flat_map(|value| steps(value, name)).collect()
        }
        _ => vec![value],
    }
}

fn kind(step: &Value) -> &str {
    step["type"].as_str().unwrap_or("?")
}

fn text(value: &Value) -> Result<&str, Problem> {
    let text = value.as_str().filter(|text| !text.is_empty());
    text.ok_or_else(|| Problem::Unsupported("a step with something else than text".into()))
}

fn regex(pattern: &str) -> Result<Pattern, Problem> {
    let unsupported = |error| Problem::Unsupported(format!("the pattern {pattern}: {error}"));
    Pattern::regex(pattern).map_err(unsupported)
}

fn unsupported(what: &str, step: &Value) -> Problem {
    let mut step = step.to_string();
    if step.len() > 200 {
        step = format!("{}…", step.chars().take(200).collect::<String>());
    }
    Problem::Unsupported(format!("the {what} {step}"))
}

impl RawVocab<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Ids(tokens) => tokens.len(),
            Self::Scores(tokens) => tokens.len(),
        }
    }

    fn each(&self, mut each: impl FnMut(&str, u32) -> Result<(), Problem>) -> Result<(), Problem> {
        match self {
            Self::Ids(tokens) => tokens
                .iter()
                .try_for_each(|(token, id)| each(&token.0, *id)),
            Self::Scores(tokens) => {
                let mut tokens = tokens.iter().enumerate();
                tokens.try_for_each(|(id, (token, _))| each(&token.0, id as u32))
            }
        }
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for Text<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Text<'de>;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("text")
            }

            fn visit_borrowed_str<E>(self, text: &'de str) -> Result<Self::Value, E> {
                Ok(Text(Cow::Borrowed(text)))
            }

            fn visit_str<E>(self, text: &str) -> Result<Self::Value, E> {
                Ok(Text(Cow::Owned(text.to_owned())))
            }
        }
        deserializer.deserialize_str(Read)
    }
}

impl<'de: 'a, 'a> Deserialize<'de> for RawVocab<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawVocab<'de>;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a list of tokens")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut tokens = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    tokens.push(entry);
                }
                Ok(RawVocab::Ids(tokens))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut list: A) -> Result<Self::Value, A::Error> {
                let mut tokens = Vec::new();
                while let Some(entry) = list.next_element()? {
                    tokens.push(entry);
                }
                Ok(RawVocab::Scores(tokens))
            }
        }
        deserializer.deserialize_any(Read)
    }
}

/// Older files write a pair as one text with a space.
impl<'de: 'a, 'a> Deserialize<'de> for Pair<'a> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Pair<'de>;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a pair of tokens")
            }

            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                text: &'de str,
            ) -> Result<Self::Value, E> {
                let (left, right) = split(text).ok_or_else(|| E::custom("not a pair"))?;
                Ok(Pair(left.into(), right.into()))
            }

            fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<Self::Value, E> {
                let (left, right) = split(text).ok_or_else(|| E::custom("not a pair"))?;
                Ok(Pair(left.to_owned().into(), right.to_owned().into()))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut list: A) -> Result<Self::Value, A::Error> {
                let mut next = || {
                    let text: Option<Text> = list.next_element()?;
                    text.ok_or_else(|| serde::de::Error::custom("not a pair"))
                };
                let pair = Pair(next()?.0, next()?.0);
                Ok(pair)
            }
        }
        deserializer.deserialize_any(Read)
    }
}

pub(super) fn split(pair: &str) -> Option<(&str, &str)> {
    pair.split_once(' ')
        .filter(|(_, right)| !right.contains(' '))
}
