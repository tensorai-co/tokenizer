use std::path::Path;

use serde_json::Value;

use super::read_if_there;
use crate::{Error, Result, SpecialTokens};

/// The files next to the tokenizer
pub(super) struct Settings {
    /// `tokenizer_config.json`, or `Null`
    pub config: Value,
    generation: Value,
    model: Value,
    /// All chat templates in one text
    template: String,
}

/// A token in `tokenizer_config.json`
pub(super) struct ConfigToken<'a> {
    pub id: u32,
    pub content: &'a str,
    pub special: bool,
}

impl Settings {
    pub fn read(folder: &Path) -> Result<Self> {
        let json = |name: &str| -> Result<Value> {
            let path = folder.join(name);
            let Some(bytes) = read_if_there(&path)? else {
                return Ok(Value::Null);
            };
            serde_json::from_slice(&bytes).map_err(|error| Error::Invalid {
                path,
                reason: error.to_string(),
            })
        };
        let config = json("tokenizer_config.json")?;
        let mut template = String::new();
        for value in [
            &config["chat_template"],
            &json("chat_template.json")?["chat_template"],
        ] {
            add_text(value, &mut template);
        }
        if let Some(bytes) = read_if_there(&folder.join("chat_template.jinja"))? {
            template.push_str(&String::from_utf8_lossy(&bytes));
        }
        Ok(Self {
            config,
            generation: json("generation_config.json")?,
            model: json("config.json")?,
            template,
        })
    }

    /// Whether users must not be able to write this token.
    ///
    /// Not all files mark the tokens for roles, such as `<｜User｜>` in DeepSeek-R1. So
    /// this looks into the chat template, too. Some templates also contain added tokens
    /// that are ordinary text, such as line breaks or `/think`.
    pub fn is_control(&self, token: &str, special: bool) -> bool {
        let looks = token.contains(['<', '[', '｜']) && token.chars().nth(1).is_some();
        special || (looks && self.template.contains(token))
    }

    /// The same for lists where any word can be an added token. Pieces of the template's
    /// code, such as `["`, are no control tokens.
    pub fn is_control_word(&self, word: &str) -> bool {
        let inner = |open, close| word.strip_prefix(open)?.strip_suffix(close);
        let inner = inner('<', '>').or_else(|| inner('[', ']'));
        inner.is_some_and(|inner| {
            inner.contains(char::is_alphabetic) && !inner.contains(['\'', '"'])
        }) && self.template.contains(word)
    }

    pub fn class(&self) -> &str {
        self.config["tokenizer_class"].as_str().unwrap_or_default()
    }

    /// `added_tokens_decoder`
    pub fn tokens(&self) -> impl Iterator<Item = ConfigToken<'_>> {
        let tokens = self.config["added_tokens_decoder"].as_object();
        tokens.into_iter().flatten().filter_map(|(id, token)| {
            Some(ConfigToken {
                id: id.parse().ok()?,
                content: token["content"].as_str()?,
                special: token["special"].as_bool().unwrap_or(false),
            })
        })
    }

    /// `prefix` is what the tokenizer's own file wants before plain text, if it can say so.
    pub fn special_tokens(
        &self,
        id: impl Fn(&str) -> Option<u32>,
        prefix: Option<Vec<u32>>,
    ) -> SpecialTokens {
        let named = |name: &str| {
            let token = &self.config[name];
            id(token.as_str().or_else(|| token["content"].as_str())?)
        };
        let mut eos = Vec::new();
        for value in [
            &self.generation["eos_token_id"],
            &self.model["eos_token_id"],
        ] {
            // One number or a list
            let list = value
                .as_array()
                .map_or(std::slice::from_ref(value), Vec::as_slice);
            eos.extend(list.iter().filter_map(Value::as_u64).map(|id| id as u32));
            if !eos.is_empty() {
                break;
            }
        }
        eos.extend(named("eos_token"));
        // Some models have more of them only here, by name. Others can be any text.
        let texts = self.generation["stop_strings"]
            .as_array()
            .into_iter()
            .flatten();
        eos.extend(texts.filter_map(Value::as_str).filter_map(&id));
        let (mut bos, mut names) = (named("bos_token"), eos.is_empty());
        if self.config.is_null() {
            // Nothing says it, but these names are always used the same way.
            bos = id("<s>");
            names &= bos.is_some();
        } else {
            names = false;
        }
        if names {
            eos.extend(id("</s>"));
        }
        let mut seen = Vec::new();
        eos.retain(|id| {
            !seen.contains(id) && {
                seen.push(*id);
                true
            }
        });
        let prefix = match (self.config["add_bos_token"].as_bool(), prefix) {
            (Some(true), _) if bos.is_some() => bos.into_iter().collect(),
            // If the files disagree, the tokenizer's own file counts, as in Transformers.
            (_, Some(prefix)) => prefix,
            (Some(false), None) => Vec::new(),
            // Files without a place for it: Llama and Mistral always start with `<s>`.
            (_, None) => bos.filter(|_| bos == id("<s>")).into_iter().collect(),
        };
        SpecialTokens { bos, prefix, eos }
    }
}

/// Finds all text in a chat template, which can also be a list with names.
fn add_text(value: &Value, text: &mut String) {
    match value {
        Value::String(value) => text.push_str(value),
        Value::Array(values) => values.iter().for_each(|value| add_text(value, text)),
        Value::Object(values) => values.values().for_each(|value| add_text(value, text)),
        _ => (),
    }
}
