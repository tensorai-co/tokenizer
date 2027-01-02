//! A file that cannot be used exactly gives an error, never wrong tokens.

mod common;

use std::fs;

use common::folder;
use serde_json::{Value, json};
use tokenizer::{Error, Tokenizer};

fn open(files: &[(&str, &[u8])]) -> Result<Tokenizer, Error> {
    let folder = tempfile::tempdir().unwrap();
    for (name, content) in files {
        fs::write(folder.path().join(name), content).unwrap();
    }
    Tokenizer::open(folder.path())
}

fn tokenizer_json() -> Value {
    serde_json::from_slice(&fs::read(folder("qwen").join("tokenizer.json")).unwrap()).unwrap()
}

#[test]
fn says_what_is_missing() {
    let error = open(&[("config.json", b"{}")]).unwrap_err();
    assert!(matches!(error, Error::Missing(_)));
    assert!(
        error
            .to_string()
            .contains("tokenizer.json, tekken.json, tiktoken.model, hy.tiktoken")
    );
    assert!(matches!(
        Tokenizer::open("does/not/exist.json"),
        Err(Error::Io { .. })
    ));
}

#[test]
fn says_what_is_not_supported() {
    let changes: [(&str, Value, &str); 9] = [
        ("/model/type", json!("WordPiece"), "WordPiece"),
        ("/model/dropout", json!(0.1), "dropout"),
        ("/model/end_of_word_suffix", json!("</w>"), "suffix"),
        ("/normalizer", json!({"type": "Lowercase"}), "Lowercase"),
        (
            "/pre_tokenizer",
            json!({"type": "Whitespace"}),
            "Whitespace",
        ),
        (
            "/pre_tokenizer/pretokenizers/0/pattern/Regex",
            json!("(?<!a{2,})(b"),
            "pattern",
        ),
        ("/decoder", json!({"type": "WordPiece"}), "WordPiece"),
        ("/decoder", json!(null), "decoder"),
        ("/added_tokens/0/single_word", json!(true), "single_word"),
    ];
    for (path, value, what) in changes {
        let mut file = tokenizer_json();
        *file.pointer_mut(path).unwrap() = value;
        let error = open(&[("tokenizer.json", file.to_string().as_bytes())]).unwrap_err();
        assert!(
            matches!(error, Error::Unsupported { .. }),
            "{path}: {error}"
        );
        assert!(error.to_string().contains(what), "{path}: {error}");
    }
    let vocab = open(&[("vocab.json", b"{}"), ("merges.txt", b"")]).unwrap_err();
    assert!(vocab.to_string().contains("class"), "{vocab}");
}

#[test]
fn damaged_files_are_errors() {
    let mut file = tokenizer_json();
    file["model"]["merges"][0] = json!(["not", "there"]);
    let error = open(&[("tokenizer.json", file.to_string().as_bytes())]).unwrap_err();
    assert!(matches!(error, Error::Invalid { .. }), "{error}");

    let mut file = tokenizer_json();
    file["model"]["vocab"]["new"] = json!(4_000_000_000_u32);
    let error = open(&[("tokenizer.json", file.to_string().as_bytes())]).unwrap_err();
    assert!(matches!(error, Error::Invalid { .. }), "{error}");
}

#[test]
fn cut_files_never_crash() {
    for (name, file) in [
        ("qwen", "tokenizer.json"),
        ("mistral", "tekken.json"),
        ("kimi", "tiktoken.model"),
        ("hunyuan", "hy.tiktoken"),
        ("sentencepiece", "tokenizer.model"),
    ] {
        let whole = fs::read(folder(name).join(file)).unwrap();
        for part in 0..60 {
            let mut bytes = whole.clone();
            bytes.truncate(whole.len() * part / 60);
            let _ = open(&[(file, &bytes)]);
            // One wrong byte
            let mut bytes = whole.clone();
            bytes[whole.len() * part / 60] ^= 0x15;
            if let Ok(tokenizer) = open(&[(file, &bytes)]) {
                let _ = tokenizer.encode("Hello 123, how are you?");
            }
        }
    }
}

#[test]
fn all_end_tokens_are_found() {
    let file = fs::read(folder("qwen").join("tokenizer.json")).unwrap();
    let config = json!({"bos_token": null, "eos_token": {"content": "<|im_end|>"}}).to_string();
    let open = |generation: Value| {
        let generation = generation.to_string();
        let files = [
            ("tokenizer.json", &file[..]),
            ("tokenizer_config.json", config.as_bytes()),
            ("generation_config.json", generation.as_bytes()),
        ];
        open(&files).unwrap()
    };
    let tokenizer = open(json!({}));
    let end = tokenizer.token_to_id("<|im_end|>").unwrap();
    assert_eq!(tokenizer.special_tokens().eos, [end]);
    assert_eq!(tokenizer.special_tokens().bos, None);
    assert_eq!(
        open(json!({"eos_token_id": 7})).special_tokens().eos,
        [7, end]
    );
    assert_eq!(
        open(json!({"eos_token_id": [end, 7]})).special_tokens().eos,
        [end, 7]
    );
    // Text that is not a token cannot be one of them.
    let texts = json!({"eos_token_id": 7, "stop_strings": ["<|im_start|>", "no token"]});
    let start = tokenizer.token_to_id("<|im_start|>").unwrap();
    assert_eq!(open(texts).special_tokens().eos, [7, end, start]);
}

#[test]
fn plain_text_can_need_a_beginning() {
    let mut file = tokenizer_json();
    let end = json!({"SpecialToken": {"id": "<|im_end|>", "type_id": 0}});
    let text = json!({"Sequence": {"id": "A", "type_id": 0}});
    let prefix = |file: &Value, config: Value| {
        let (file, config) = (file.to_string(), config.to_string());
        let files = [
            ("tokenizer.json", file.as_bytes()),
            ("tokenizer_config.json", config.as_bytes()),
        ];
        open(&files).unwrap().special_tokens().prefix.clone()
    };
    file["post_processor"] = Value::Null;
    let id = open(&[("tokenizer.json", file.to_string().as_bytes())]).unwrap();
    let id = id.token_to_id("<|im_end|>").unwrap();
    assert!(prefix(&file, json!({"bos_token": "<|im_end|>"})).is_empty());
    let config = json!({"bos_token": "<|im_end|>", "add_bos_token": true});
    assert_eq!(prefix(&file, config), [id]);

    file["post_processor"] = json!({"type": "Sequence", "processors": [
        {"type": "ByteLevel"},
        {"type": "TemplateProcessing", "single": [end, end, text, end],
            "special_tokens": {"<|im_end|>": {"ids": [id]}}},
    ]});
    // The file counts more than a `false` next to it.
    assert_eq!(prefix(&file, json!({"add_bos_token": false})), [id, id]);
}

#[test]
fn tokens_can_be_only_in_the_settings() {
    let mut file = tokenizer_json();
    let count = file["added_tokens"].as_array().unwrap().len();
    let last = file["added_tokens"].as_array_mut().unwrap().pop().unwrap();
    let id = last["id"].as_u64().unwrap().to_string();
    let config = json!({"added_tokens_decoder": {id: last}}).to_string();
    let changed = file.to_string();
    let files = [
        ("tokenizer.json", changed.as_bytes()),
        ("tokenizer_config.json", config.as_bytes()),
    ];
    let content = last["content"].as_str().unwrap();
    let whole = tokenizer_json().to_string();
    let whole = open(&[("tokenizer.json", whole.as_bytes())]).unwrap();
    assert!(count > 0);
    let changed = open(&files).unwrap();
    assert_eq!(changed.token_to_id(content), whole.token_to_id(content));
    assert_eq!(changed.vocab_size(), whole.vocab_size());
}

#[test]
fn added_tokens_get_the_same_numbers_as_in_hugging_face() {
    // The number in the file does not count, and a token can be there twice.
    let mut file = tokenizer_json();
    let count = file["model"]["vocab"].as_object().unwrap().len() as u32;
    let token = |content: &str| {
        let mut token = file["added_tokens"][0].clone();
        token["content"] = json!(content);
        token["id"] = json!(9999);
        token
    };
    let tokens = json!([
        token("<a>"),
        token("<b>"),
        token("<b>"),
        token("<c>"),
        token("a")
    ]);
    file["added_tokens"] = tokens;
    let tokenizer = open(&[("tokenizer.json", file.to_string().as_bytes())]).unwrap();
    let ids = ["<a>", "<b>", "<c>"].map(|token| tokenizer.token_to_id(token));
    assert_eq!(ids, [Some(count), Some(count + 1), Some(count + 2)]);
    let known = file["model"]["vocab"]["a"].as_u64().unwrap() as u32;
    assert_eq!(tokenizer.token_to_id("a"), Some(known));
}

#[test]
fn an_unknown_token_is_needed_only_without_bytes() {
    let mut file = tokenizer_json();
    file["model"]["unk_token"] = json!("[UNK]");
    open(&[("tokenizer.json", file.to_string().as_bytes())]).unwrap();

    file["model"]["vocab"].as_object_mut().unwrap().remove("$");
    let error = open(&[("tokenizer.json", file.to_string().as_bytes())]).unwrap_err();
    assert!(error.to_string().contains("[UNK]"), "{error}");
}

#[test]
fn words_of_the_template_are_not_control_tokens() {
    // Here, all words are added tokens, as in InternLM3. A template's code contains many.
    let model = fs::read(folder("sentencepiece_words").join("tokenizer.model")).unwrap();
    let config = json!({"chat_template": "{% if 1 < 2 %}the dog{{ m[\"a\"] }}{% endif %}"});
    let config = config.to_string();
    let files = [
        ("tokenizer.model", &model[..]),
        ("tokenizer_config.json", config.as_bytes()),
    ];
    let tokenizer = open(&files).unwrap();
    for word in ["the dog", "[", "[\"", "<"] {
        let id = tokenizer.token_to_id(word).unwrap();
        assert!(tokenizer.encode(word).unwrap().contains(&id), "{word}");
    }
}

#[test]
fn a_normalizer_can_replace_a_pattern() {
    let mut file = tokenizer_json();
    let encode = |file: &Value, text| {
        let bytes = serde_json::to_vec(file).unwrap();
        let tokenizer = open(&[("tokenizer.json", &bytes)]).unwrap();
        tokenizer.encode(text).unwrap()
    };
    let expected = encode(&file, "a-b-c");
    file["normalizer"] = json!({"type": "Sequence", "normalizers": [
        {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": "-"},
        {"type": "Replace", "pattern": {"String": "!"}, "content": ""},
    ]});
    assert_eq!(encode(&file, "a \n b! c"), expected);
    assert_eq!(encode(&file, "a-b-c"), expected);
}
