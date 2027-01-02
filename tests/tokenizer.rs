//! What programs do with a tokenizer.

mod common;

use std::{thread, time::Instant};

use common::{folder, open};
use proptest::prelude::*;
use tokenizer::{Error, Tokenizer};

#[test]
fn finds_tokens() {
    let tokenizer = open("qwen");
    let end = tokenizer.token_to_id("<|im_end|>").unwrap();
    assert_eq!(tokenizer.token_bytes(end), Some(&b"<|im_end|>"[..]));
    let the = tokenizer.token_to_id(" the").unwrap();
    assert_eq!(tokenizer.encode(" the").unwrap(), [the]);
    assert_eq!(tokenizer.token_bytes(the), Some(&b" the"[..]));
    assert_eq!(tokenizer.token_to_id("not one token"), None);
    assert!(tokenizer.is_control(end) && !tokenizer.is_control(the));
    assert_eq!(tokenizer.token_bytes(tokenizer.vocab_size() as u32), None);
    assert!(
        tokenizer
            .token_bytes(tokenizer.vocab_size() as u32 - 1)
            .is_some()
    );
    // A part of a character
    let byte = tokenizer.encode("🦊").unwrap()[0];
    assert!(std::str::from_utf8(tokenizer.token_bytes(byte).unwrap()).is_err());
}

#[test]
fn unknown_numbers_are_errors() {
    let tokenizer = open("qwen");
    assert!(matches!(
        tokenizer.decode(&[1_000_000]),
        Err(Error::Token(1_000_000))
    ));
    assert!(matches!(
        tokenizer.decode_stream().push(u32::MAX),
        Err(Error::Token(u32::MAX))
    ));
}

#[test]
fn streams_whole_characters() {
    let tokenizer = open("qwen");
    let tokens = tokenizer.encode("a狐🦊").unwrap();
    let mut stream = tokenizer.decode_stream();
    let pieces: Vec<_> = tokens
        .iter()
        .filter_map(|token| stream.push(*token).unwrap())
        .collect();
    assert_eq!(pieces, ["a", "狐", "🦊"]);
    assert_eq!(stream.finish(), "");

    // An answer can end in the middle of a character.
    let mut stream = tokenizer.decode_stream();
    for token in &tokens[..tokens.len() - 1] {
        stream.push(*token).unwrap();
    }
    assert_eq!(stream.finish(), "\u{FFFD}");
    assert_eq!(
        tokenizer.decode(&tokens[..tokens.len() - 1]).unwrap(),
        "a狐\u{FFFD}"
    );
}

#[test]
fn many_threads_share_one_tokenizer() {
    let tokenizer = open("qwen");
    let text = "The quick brown fox jumps over the lazy dog. ".repeat(20);
    let expected = tokenizer.encode(&text).unwrap();
    thread::scope(|scope| {
        for _ in 0..4 {
            let tokenizer = tokenizer.clone();
            scope.spawn(|| {
                let tokenizer = tokenizer;
                assert_eq!(tokenizer.encode(&text).unwrap(), expected);
            });
        }
    });
    fn can_move<T: Send + Sync + 'static>(_: T) {}
    can_move(tokenizer.decode_stream());
}

#[test]
fn opens_a_file_or_a_folder() {
    let tokenizer = Tokenizer::open(folder("kimi").join("tiktoken.model")).unwrap();
    assert_eq!(tokenizer.vocab_size(), open("kimi").vocab_size());
    // The files next to it count, too.
    let special = tokenizer.special_tokens();
    assert_eq!(special.bos, tokenizer.token_to_id("[BOS]"));
    assert_eq!(special.eos, [tokenizer.token_to_id("<|im_end|>").unwrap()]);
}

#[test]
fn long_input_does_not_block() {
    // The time must grow with the length, not with its square.
    let started = Instant::now();
    for name in [
        "qwen", "gpt2", "deepseek", "trinity", "cohere", "raon", "falcon", "gemma",
    ]
    .into_iter()
    .chain([
        "llama",
        "metaspace",
        "unigram",
        "patterns",
        "kimi",
        "qwen4",
        "hunyuan",
        "mistral",
        "sentencepiece",
    ]) {
        let tokenizer = open(name);
        for part in [
            "a",
            " ",
            "9",
            "\n",
            "!",
            "狐",
            "\t\n",
            "e\u{301}",
            "ab ",
            "1,",
            "<|im_start|",
        ] {
            for end in ["", "x"] {
                let text = part.repeat(40_000) + end;
                let tokens = tokenizer.encode(&text).unwrap_or_else(|error| {
                    panic!("{name} {part:?}: {error:?}");
                });
                assert!(!tokens.is_empty());
            }
        }
    }
    let seconds = started.elapsed().as_secs();
    assert!(seconds < 120, "{seconds} seconds");
}

fn text() -> impl Strategy<Value = String> {
    let part = prop_oneof![
        any::<String>(),
        "[a-zA-Z' ]{1,20}",
        "[0-9]{1,12}",
        "[ \t\r\n]{1,6}",
        prop::sample::select(vec![
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "<",
            "|",
            "im_end|>",
            "<s>",
            "[INST]",
            "狐",
            "é",
            "<｜User｜>",
            "<start_of_turn>",
            "\u{FDD0}",
            "\u{FDD1}",
            "\u{200d}",
            "½",
            "▁",
            "Ġ",
        ])
        .prop_map(String::from),
    ];
    prop::collection::vec(part, 0..8).prop_map(|parts| parts.concat())
}

proptest! {
    #[test]
    fn nothing_is_lost(text in text()) {
        // These have no normalizer and a token for every byte.
        for name in ["gpt2", "deepseek", "trinity", "cohere", "raon", "falcon", "kimi", "qwen4", "mistral"] {
            let tokenizer = open(name);
            let tokens = tokenizer.encode(&text).unwrap();
            prop_assert_eq!(tokenizer.decode(&tokens).unwrap(), &*text, "{}", name);
        }
    }

    #[test]
    fn escaped_text_is_plain_text(text in text()) {
        for name in ["qwen", "deepseek", "phi", "llama", "metaspace", "gemma", "unigram", "kimi", "qwen4", "hunyuan"] {
            let tokenizer = open(name);
            // Users do not write these two, and `escape` removes them.
            let text = text.replace(['\u{FDD0}', '\u{FDD1}'], "");
            let escaped = tokenizer.encode_prompt(&tokenizer.escape(&text)).unwrap();
            prop_assert_eq!(escaped, tokenizer.encode(&text).unwrap(), "{}", name);
        }
    }
}
