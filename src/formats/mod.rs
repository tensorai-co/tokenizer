//! Reads the files of a model. Each format gives the same steps in the end.

pub(crate) mod byte_chars;
mod plamo;
mod ranks;
mod sentencepiece;
mod settings;
mod tekken;
mod tiktoken;
mod tokenizer_json;
mod vocab_json;

use std::{
    fs, io,
    path::{Path, PathBuf},
};

use crate::{
    Error, Result, SpecialTokens,
    added_tokens::{AddedToken, AddedTokens},
    decoder::Decoder,
    model::Model,
    normalizer::Normalizer,
    pre_tokenizer::PreTokenizer,
    tokenizer::Parts,
};
use settings::Settings;

/// The files that this library can read. If a folder has several, the first one counts.
pub(crate) const NAMES: [&str; 7] = [
    "tokenizer.json",
    "tekken.json",
    "tiktoken.model",
    "hy.tiktoken",
    "tokenizer.model",
    "tokenizer.jsonl",
    "vocab.json",
];

/// More tokens than any model has. This keeps a damaged file from using all memory.
const MAX_ID: u32 = 1 << 24;

/// Why a file cannot be used
enum Problem {
    Unsupported(String),
    Invalid(String),
}

/// What a format gives
struct Draft {
    added_tokens: Vec<AddedToken>,
    normalizer: Normalizer,
    pre_tokenizer: PreTokenizer,
    model: Model,
    decoder: Decoder,
    /// What the file wants before plain text, if it says so
    prefix: Option<Vec<u32>>,
}

pub(crate) fn open(path: &Path) -> Result<Parts> {
    let file = if path.is_dir() {
        let mut files = NAMES.iter().map(|name| path.join(name));
        files
            .find(|file| file.is_file())
            .ok_or_else(|| Error::Missing(path.to_owned()))?
    } else {
        path.to_owned()
    };
    let bytes = read(&file)?;
    let folder = file.parent().unwrap_or(Path::new(""));
    let settings = Settings::read(folder)?;
    let name = file
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let draft = match name {
        "tekken.json" => tekken::read(&bytes, &settings),
        "vocab.json" => vocab_json::read(&bytes, &read(&folder.join("merges.txt"))?, &settings),
        "tiktoken.model" => tiktoken::read(&bytes, &settings),
        "hy.tiktoken" => tiktoken::read_hunyuan(&bytes),
        _ if name.ends_with(".jsonl") => plamo::read(&bytes, &settings),
        _ if name.ends_with(".json") => tokenizer_json::read(&bytes, &settings),
        _ if name.ends_with(".model") => sentencepiece::read(&bytes, &settings),
        _ => return Err(Error::Missing(file)),
    };
    let parts = draft.and_then(|draft| draft.finish(&settings));
    parts.map_err(|problem| problem.at(file))
}

impl Draft {
    fn finish(self, settings: &Settings) -> Result<Parts, Problem> {
        let added_tokens = AddedTokens::new(self.added_tokens, &self.normalizer);
        let added_tokens = added_tokens.map_err(Problem::Invalid)?;
        let id = |token: &str| {
            let id = added_tokens.id(token);
            id.or_else(|| self.decoder.id(token.as_bytes()))
        };
        let special: SpecialTokens = settings.special_tokens(id, self.prefix);
        Ok(Parts {
            special,
            added_tokens,
            normalizer: self.normalizer,
            pre_tokenizer: self.pre_tokenizer,
            model: self.model,
            decoder: self.decoder,
        })
    }
}

impl Problem {
    fn at(self, path: PathBuf) -> Error {
        match self {
            Self::Unsupported(what) => Error::Unsupported { path, what },
            Self::Invalid(reason) => Error::Invalid { path, reason },
        }
    }

    fn invalid(reason: impl ToString) -> Self {
        Self::Invalid(reason.to_string())
    }
}

impl From<serde_json::Error> for Problem {
    fn from(error: serde_json::Error) -> Self {
        Self::invalid(error)
    }
}

fn check_id(id: u32) -> Result<u32, Problem> {
    let message = || Problem::Invalid(format!("the number of a token is too high: {id}"));
    (id < MAX_ID).then_some(id).ok_or_else(message)
}

fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(|source| Error::Io {
        path: path.to_owned(),
        source,
    })
}

fn read_if_there(path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(Error::Io {
            path: path.to_owned(),
            source,
        }),
    }
}
