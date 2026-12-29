//! Compares the tokens of a real model with those of another library.
//!
//!     cargo run --release --example compare FOLDER TEXTS.json EXPECTED.json
//!
//! `tests/reference.py` writes both JSON files.

use std::{fs, process::ExitCode, time::Instant};

use serde::{Deserialize, de::DeserializeOwned};
use tokenizer::Tokenizer;

#[derive(Deserialize)]
struct Expected {
    /// The tokens of each text
    texts: Vec<Vec<u32>>,
    /// Finished prompts with control tokens
    #[serde(default)]
    prompts: Vec<(String, Vec<u32>)>,
    /// Tokens and their text
    #[serde(default)]
    decode: Vec<(Vec<u32>, String)>,
}

type Any<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> Any<ExitCode> {
    let paths: Vec<_> = std::env::args().skip(1).collect();
    let [folder, texts, expected] = &paths[..] else {
        return Err("needs FOLDER TEXTS.json EXPECTED.json".into());
    };
    let started = Instant::now();
    let tokenizer = Tokenizer::open(folder)?;
    let loading = started.elapsed();
    let texts: Vec<String> = read(texts)?;
    let expected: Expected = read(expected)?;
    assert_eq!(
        texts.len(),
        expected.texts.len(),
        "the files do not belong together"
    );

    let mut report = Report::default();
    let started = Instant::now();
    let tokens: Vec<_> = texts
        .iter()
        .map(|text| tokenizer.encode(text))
        .collect::<Result<_, _>>()?;
    let encoding = started.elapsed();
    for ((text, tokens), expected) in texts.iter().zip(&tokens).zip(&expected.texts) {
        report.check("text", text, tokens, expected);
        // What a user writes must not depend on the way it is encoded.
        let escaped = tokenizer.encode_prompt(&tokenizer.escape(text))?;
        report.check("escaped text", text, &escaped, tokens);
    }
    for (prompt, expected) in &expected.prompts {
        report.check(
            "prompt",
            prompt,
            &tokenizer.encode_prompt(prompt)?,
            expected,
        );
    }
    for (tokens, expected) in &expected.decode {
        report.check(
            "decoded",
            &format!("{tokens:?}"),
            &tokenizer.decode(tokens)?,
            expected,
        );
        let mut stream = tokenizer.decode_stream();
        let mut text = String::new();
        for token in tokens {
            text.extend(stream.push(*token)?);
        }
        text.push_str(&stream.finish());
        report.check("streamed", &format!("{tokens:?}"), &text, expected);
    }

    let size: usize = texts.iter().map(String::len).sum();
    println!(
        "{} {}/{} different, opened in {loading:.0?}, {:.1} MB/s  {folder}",
        if report.different == 0 {
            "same"
        } else {
            "DIFFERENT"
        },
        report.different,
        report.checked,
        size as f64 / 1e6 / encoding.as_secs_f64(),
    );
    Ok(if report.different == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

#[derive(Default)]
struct Report {
    checked: usize,
    different: usize,
}

impl Report {
    fn check<T: PartialEq + std::fmt::Debug>(
        &mut self,
        what: &str,
        input: &str,
        ours: &T,
        expected: &T,
    ) {
        self.checked += 1;
        if ours == expected {
            return;
        }
        self.different += 1;
        if self.different <= 3 {
            let (ours, expected) = (format!("{ours:?}"), format!("{expected:?}"));
            let same = ours
                .bytes()
                .zip(expected.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            // The first difference, with a little of what comes before it
            let from = |text: &str| {
                let text = &text.as_bytes()[same.saturating_sub(40)..];
                String::from_utf8_lossy(&text[..text.len().min(120)]).into_owned()
            };
            println!(
                "  {what}: {}",
                format!("{input:?}").chars().take(300).collect::<String>()
            );
            println!("    ours     …{}", from(&ours));
            println!("    expected …{}", from(&expected));
        }
    }
}

fn read<T: DeserializeOwned>(path: &str) -> Any<T> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
