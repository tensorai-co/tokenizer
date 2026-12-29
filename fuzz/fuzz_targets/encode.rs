//! No text may panic or become a control token, and nothing of it may get lost.
#![no_main]

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use tokenizer::Tokenizer;

/// Whether decoding gives exactly the same text again
const TOKENIZERS: [(&str, bool); 9] = [
    ("gpt2", true),
    ("deepseek", true),
    ("cohere", true),
    ("raon", true),
    ("falcon", true),
    ("kimi", true),
    ("qwen", false),
    ("gemma", false),
    ("unigram", false),
];

static OPEN: LazyLock<Vec<(Tokenizer, Vec<u32>, bool)>> = LazyLock::new(|| {
    let open = |(name, exact): &(&str, bool)| {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/").to_owned() + name;
        let tokenizer = Tokenizer::open(folder).unwrap();
        let names = [
            "<|im_start|>", "<|im_end|>", "<think>", "<｜User｜>", "<｜Assistant｜>", "<s>", "</s>",
            "[INST]", "<start_of_turn>", "<end_of_turn>", "[BOS]", "<|im_user|>",
        ];
        let control = names.iter().filter_map(|name| tokenizer.token_to_id(name)).collect();
        (tokenizer, control, *exact)
    };
    TOKENIZERS.iter().map(open).collect()
});

fuzz_target!(|text: &str| {
    for (tokenizer, control, exact) in &*OPEN {
        let tokens = tokenizer.encode(text).unwrap();
        assert!(!tokens.iter().any(|token| control.contains(token)));
        if *exact {
            assert_eq!(tokenizer.decode(&tokens).unwrap(), text);
        }
        let escaped = tokenizer.encode_prompt(&tokenizer.escape(text)).unwrap();
        assert!(!escaped.iter().any(|token| control.contains(token)));
        tokenizer.encode_prompt(text).unwrap();
    }
});
