use std::{fmt, io, path::PathBuf};

/// What went wrong.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The folder has none of the files that this library can read.
    Missing(PathBuf),
    /// The file needs something that this library cannot do exactly.
    Unsupported {
        /// The file
        path: PathBuf,
        /// What it needs
        what: String,
    },
    /// The file is damaged.
    Invalid {
        /// The file
        path: PathBuf,
        /// What is wrong with it
        reason: String,
    },
    /// A file could not be read.
    Io {
        /// The file
        path: PathBuf,
        /// The reason
        source: io::Error,
    },
    /// There is no token with this number.
    Token(u32),
    /// Cutting the text into words needed too many steps.
    Pattern(Box<dyn std::error::Error + Send + Sync>),
}

/// A result with this crate's [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(path) => {
                let names = crate::formats::NAMES.join(", ");
                write!(f, "{} has no tokenizer: none of {names}", path.display())
            }
            Self::Unsupported { path, what } => {
                write!(f, "{} is not supported: {what}", path.display())
            }
            Self::Invalid { path, reason } => {
                write!(f, "{} is not valid: {reason}", path.display())
            }
            Self::Io { path, .. } => write!(f, "cannot read {}", path.display()),
            Self::Token(id) => write!(f, "there is no token {id}"),
            Self::Pattern(_) => f.write_str("cannot cut this text into words"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Pattern(source) => Some(source.as_ref()),
            _ => None,
        }
    }
}
