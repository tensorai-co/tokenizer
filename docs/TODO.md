# TODO

What `tokenizer` can do today, and what comes next.

- [x] **1. Byte-level BPE** from `tokenizer.json`, as in Qwen, DeepSeek and gpt-oss
- [x] **2. Safety:** `encode`, `escape` and `encode_prompt`
- [x] **3. BPE from characters,** as in Llama 2 and Gemma
- [x] **4. Other files:** `tekken.json`, `tiktoken.model`, `tokenizer.model`, and
      `vocab.json` with `merges.txt`
- [x] **5. Unigram,** as in Pharia
- [ ] **6. GGUF:** the `gguf` library will read the file, and this one will need a way to
      build a tokenizer from its lists.

Smaller things, when somebody needs them:

- [ ] Positions of the tokens in the text
- [ ] Remember the tokens of words that are not one token. `tokenizers` 1.0 does, and is
      2 to 7 times as fast with text that it has seen before.
- [ ] Faster Unigram. It is several times slower than BPE.
- [ ] SentencePiece files with Unigram, or with rules that change the text. No language
      model in our survey had one without a `tokenizer.json`.

## What belongs in tokenizer

| Not in `tokenizer` | Where |
|---|---|
| Messages, chat templates, reasoning, tool calls and stop words | `llm` |
| Downloads | `hf` |
| Reading GGUF files | `gguf` |
| Making a new tokenizer from text | nowhere. We run models, we do not train them |

There is no code for one certain model, except where its file does not say how it works:
the pattern for Kimi is only in Python code, so it is also in `src/formats/tiktoken.rs`.

## How it works

Text goes through the same steps as in the files:

1. `added_tokens` finds control tokens and other fixed pieces.
2. `normalizer` changes the text, for example spaces to `▁`.
3. `pre_tokenizer` cuts it into words.
4. `model` turns each word into tokens, with `bpe` or `unigram`.
5. `decoder` goes the other way.

Each file in `src/formats/` turns one file format into these steps.

## Where it differs on purpose

The reference for `tokenizer.json` is Hugging Face's `tokenizers` 0.23. This library
gives the same tokens, including those that come from its old Unicode tables, because
models were trained that way. [MODELS.md](MODELS.md) has the results. Three things are
different:

- **Users cannot write control tokens.** In some models, a text such as `[INST]` becomes a
  control token even when special tokens are turned off: the file does not mark it as
  special, or it is also an ordinary entry in the list of tokens. Here, a token counts as
  control if it is marked as special, or if it contains `<`, `[` or `｜` and is a part of
  the chat template. In rare cases this also catches an ordinary tag, such as `<code>` in
  SmolLM3.
- **`decode` leaves out all special tokens.** In a few files, such as Amber's, `</s>`
  stays in the text there.
- **`escape` can cut a word in another place than `encode`.** This was only seen in
  InternLM3, where all words are added tokens, and only at a control token that a user
  has written.
