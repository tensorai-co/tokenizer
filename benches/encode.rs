//! How long it takes to open a tokenizer, and to encode a prompt of about 9,000 tokens.
//!
//!     TOKENIZER=models/Qwen3-0.6B TEXT=some.txt cargo bench

use std::{env, fs, hint::black_box};

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use tokenizer::Tokenizer;

fn encode(criterion: &mut Criterion) {
    let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/qwen");
    let folder = env::var("TOKENIZER").unwrap_or_else(|_| tiny.into());
    let text = match env::var("TEXT") {
        Ok(path) => fs::read_to_string(path).unwrap(),
        Err(_) => include_str!("../README.md").repeat(8),
    };
    let text: String = text.chars().take(36_000).collect();
    let tokenizer = Tokenizer::open(&folder).unwrap();
    let tokens = tokenizer.encode(&text).unwrap();

    let mut group = criterion.benchmark_group("file");
    group.sample_size(10).bench_function("open", |bencher| {
        bencher.iter(|| Tokenizer::open(black_box(&folder)).unwrap());
    });
    group.finish();

    let mut group = criterion.benchmark_group("text");
    group.throughput(Throughput::Bytes(text.len() as u64));
    // A new tokenizer does not know yet which words are one token.
    group
        .sample_size(10)
        .bench_function("encode the first text", |bencher| {
            let new = || Tokenizer::open(&folder).unwrap();
            bencher.iter_batched(
                new,
                |new| (new.encode(&text).unwrap(), new),
                BatchSize::LargeInput,
            );
        });
    group.bench_function("encode", |bencher| {
        bencher.iter(|| tokenizer.encode(black_box(&text)).unwrap());
    });
    group.bench_function("decode", |bencher| {
        bencher.iter(|| tokenizer.decode(black_box(&tokens)).unwrap());
    });
    group.finish();
}

criterion_group!(benches, encode);
criterion_main!(benches);
