//! Compares every kind of tokenizer with the library that it comes from.

mod common;

#[test]
fn encodes_like_the_reference() {
    for (name, tokenizer, expected) in common::all() {
        for (text, tokens) in &expected.texts {
            assert_eq!(&tokenizer.encode(text).unwrap(), tokens, "{name}: {text:?}");
        }
    }
}

#[test]
fn encodes_prompts_like_the_reference() {
    for (name, tokenizer, expected) in common::all() {
        for (prompt, tokens) in &expected.prompts {
            assert_eq!(
                &tokenizer.encode_prompt(prompt).unwrap(),
                tokens,
                "{name}: {prompt:?}"
            );
        }
    }
}

#[test]
fn decodes_like_the_reference() {
    for (name, tokenizer, expected) in common::all() {
        for (tokens, text) in &expected.decoded {
            assert_eq!(
                &tokenizer.decode(tokens).unwrap(),
                text,
                "{name}: {tokens:?}"
            );
        }
    }
}

#[test]
fn streams_the_same_text() {
    for (name, tokenizer, expected) in common::all() {
        for (tokens, text) in &expected.decoded {
            let mut stream = tokenizer.decode_stream();
            let mut pieces = String::new();
            for token in tokens {
                pieces.extend(stream.push(*token).unwrap());
            }
            pieces.push_str(&stream.finish());
            assert_eq!(&pieces, text, "{name}: {tokens:?}");
        }
    }
}
