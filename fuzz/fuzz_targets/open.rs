//! No file may panic, whatever is in it.
#![no_main]

use std::fs;

use libfuzzer_sys::fuzz_target;
use tokenizer::Tokenizer;

fuzz_target!(|bytes: &[u8]| {
    let Some((kind, bytes)) = bytes.split_first() else {
        return;
    };
    let names = ["tokenizer.json", "tekken.json", "tiktoken.model", "tokenizer.model"];
    let name = names[usize::from(*kind) % names.len()];
    let folder = tempfile::tempdir().unwrap();
    fs::write(folder.path().join(name), bytes).unwrap();
    if name == "tiktoken.model" {
        let class = r#"{"auto_map": {"AutoTokenizer": ["tokenization_kimi.TikTokenTokenizer"]}}"#;
        fs::write(folder.path().join("tokenizer_config.json"), class).unwrap();
    }
    if let Ok(tokenizer) = Tokenizer::open(folder.path()) {
        let _ = tokenizer.encode("Hello 123, how are you? <s>");
        let _ = tokenizer.decode(&[0, 1, 2, 300]);
    }
});
