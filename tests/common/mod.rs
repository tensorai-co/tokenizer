use std::{fs, path::PathBuf};

use serde::Deserialize;
use tokenizer::Tokenizer;

/// What another library gives, from `reference.py`
#[derive(Deserialize)]
#[allow(dead_code)]
pub struct Expected {
    pub texts: Vec<(String, Vec<u32>)>,
    #[serde(default)]
    pub prompts: Vec<(String, Vec<u32>)>,
    #[serde(default)]
    pub decoded: Vec<(Vec<u32>, String)>,
}

pub fn folder(name: &str) -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data")).join(name)
}

pub fn open(name: &str) -> Tokenizer {
    Tokenizer::open(folder(name)).unwrap()
}

#[allow(dead_code)]
pub fn all() -> impl Iterator<Item = (String, Tokenizer, Expected)> {
    fs::read_dir(folder("")).unwrap().map(|entry| {
        let name = entry.unwrap().file_name().into_string().unwrap();
        let expected = fs::read(folder(&name).join("expected.json")).unwrap();
        (
            name.clone(),
            open(&name),
            serde_json::from_slice(&expected).unwrap(),
        )
    })
}
