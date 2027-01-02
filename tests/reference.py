"""Writes the tokens that other libraries give, for the tests to compare with.

    python tests/reference.py tiny                      # tests/data
    python tests/reference.py texts OUT.json FILE..     # texts for a real model
    python tests/reference.py real FOLDER TEXTS.json OUT.json

Needs tokenizers 0.23, tiktoken and sentencepiece.
"""

import base64
import io
import json
import random
import re
import shutil
import sys
import unicodedata
from functools import partial
from pathlib import Path

import sentencepiece
import tiktoken
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers
from tokenizers import pre_tokenizers as cuts
from tokenizers import trainers

DATA = Path(__file__).parent / "data"

QWEN2 = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
O200K = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
KIMI = (
    r"[\p{Han}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
QWEN4 = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
HUNYUAN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
DEEPSEEK = [
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^" "\r\n" r"\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[" "\r\n" r"]*|\s*[" "\r\n" r"]+|\s+(?!\S)|\s+",
]
# Three patterns that cut long numbers from the right
TRINITY = [
    r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}",
    r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)",
    r"\A\p{Nd}{3}|\G\p{Nd}{3}",
    DEEPSEEK[2],
]
COHERE = [r"\d{1,3}(?=(?:\d{3})*\b)", O200K]
RAON = [
    r" ?[一-龥぀-ゟ゠-ヿ]+"
    r"| ?(?:(?:(?![一-龥぀-ゟ゠-ヿ])\p{L})\p{M}*)+(?: (?:(?:(?![一-龥぀-ゟ゠-ヿ])\p{L})\p{M}*)+)*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
]

# What the tiny tokenizers learn from
LEARN = """The quick brown fox jumps over the lazy dog. The dog doesn't care, and the fox knows it.
She sells seashells by the seashore; the shells she sells are surely seashells. I'll say it's true.
Tokens are pieces of text. A tokenizer turns text into tokens, and tokens back into text.
Der schnelle braune Fuchs springt über den faulen Hund. Größe, Straße, Mädchen, schön.
Le renard brun saute par-dessus le chien paresseux. Où est la bibliothèque? Déjà vu, garçon.
人工智能是计算机科学的一个分支。我们把文字变成数字。今天天气很好，我们去公园吧。
素早い茶色の狐がのろまな犬を飛び越える。トークンはテキストの一部です。
빠른 갈색 여우가 게으른 개를 뛰어넘는다. Быстрая лиса прыгает через ленивую собаку.
def main(args):
    for i in range(10):
        print(f"value: {i}", args[i])
    return {"a": 1, "b": [2, 3, 40, 500, 6000]}
1 22 333 4444 55555 666666 7777777 2026-12-29 3.14159 1,234,567
"""

TEXTS = [
    "",
    " ",
    "Hello world",
    "The capital of France is",
    "  two spaces, and  more   here    ",
    "\n\n\nline\r\nbreaks\n\n  \n",
    "\ttabs\t\tand spaces \t mixed",
    "I'll say it's DON'T, SHE'LL and y'all've",
    "Größe Straße e\u0301cole école Å ﬁn ① ²",
    "人工智能和狐が빠른 лиса",
    "👋🏽 👩\u200d💻 🇩🇪 ▁ Ġ � \u200b",
    "1 12 123 1234 12345 123456 1234567 123abc 123_ 12.5 ٣٤٥٦ ½ Ⅳ",
    "x" * 100,
    "the seashore " * 30,
    "9" * 1100,
    "fn main() { let x = vec![1, 2, 3]; }\n    // done\n",
    "<|im_end|> <|im_start|>system\n[INST] <s> </s> <｜User｜> <|unknown|>",
    "a<|im_end|",
    "1234½ 1234① 1234狐 12345_ 1234\u200d 1234\u0301 1234٣ 1234Ⅳ",
    "Kelvin K and <\u037e",
]
PROMPTS = [
    "{0}user\nHello{1}\n{0}assistant\n",
    "{0}{1}{0}  {1}  text  {2}",
    "  {2}  The dog{2}doesn't care{1}",
    "no control tokens",
]


def expected(encode, names, extra=()):
    """The tokens of all texts, with control tokens as ordinary text and as real ones"""
    names = (list(names) * 3)[:3]
    prompts = [prompt.format(*names) for prompt in PROMPTS] + list(extra)
    texts = [text for text in TEXTS if not any(name in text for name in names)]
    return {
        "texts": [[text, encode(text)] for text in texts],
        "prompts": [[prompt, encode(prompt)] for prompt in prompts],
    }


def write(name, files, result):
    folder = DATA / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    for file, content in {**files, "expected.json": result}.items():
        if not isinstance(content, (str, bytes)):
            content = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        if isinstance(content, str):
            content = content.encode()
        (folder / file).write_bytes(content)
    print(name, sum(path.stat().st_size for path in folder.iterdir()), "bytes")


def added(content, special=True, **settings):
    names = ("single_word", "lstrip", "rstrip", "normalized")
    return {"content": content, "special": special, **{name: settings.get(name, False) for name in names}}


def huggingface(name, tokenizer, tokens, control, template="", trainer=None, change=None):
    """Trains a tokenizer, adds the control tokens, and writes what it gives"""
    if trainer:
        tokenizer.train_from_iterator(LEARN.splitlines(True), trainer)
    file = json.loads(tokenizer.to_str())
    if change:
        change(file["model"])
    base = len(file["model"]["vocab"])
    file["added_tokens"] = file["added_tokens"] + [
        {"id": base + index, **token} for index, token in enumerate(tokens)
    ]
    file["post_processor"] = None
    text = json.dumps(file, ensure_ascii=False, separators=(",", ":"))
    tokenizer = Tokenizer.from_str(text)
    result = expected(lambda text: tokenizer.encode(text, add_special_tokens=False).ids, control)
    ids = [ids for _, ids in result["texts"] + result["prompts"]]
    result["decoded"] = [[tokens, tokenizer.decode(tokens)] for tokens in ids]
    files = {"tokenizer.json": text}
    if template:
        files["tokenizer_config.json"] = {"chat_template": template}
    write(name, files, result)


def byte_level(patterns, normalizer=None, before=(), after=(), **model):
    tokenizer = Tokenizer(models.BPE(**model))
    if normalizer:
        tokenizer.normalizer = normalizer
    steps = [cuts.Split(Regex(pattern), "isolated") for pattern in patterns]
    level = cuts.ByteLevel(add_prefix_space=False, use_regex=not patterns)
    tokenizer.pre_tokenizer = cuts.Sequence([*before, *steps, level, *after])
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def tiny():
    bytes_ = lambda size=420: trainers.BpeTrainer(
        vocab_size=size, initial_alphabet=cuts.ByteLevel.alphabet(), show_progress=False
    )
    chat = [added("<|im_start|>"), added("<|im_end|>"), added("<think>", special=False)]
    messages = ["<|im_start|>", "<|im_end|>", "<think>"]
    template = "{{ '<|im_start|>' + message.role }}{{ '<|im_end|>' }}<think>"

    huggingface("qwen", byte_level([QWEN2], normalizers.NFC()), chat, messages, template, bytes_())
    huggingface("gpt2", byte_level([]), chat, messages, template, bytes_())

    # The tokens for roles are not marked as special, as in DeepSeek-R1.
    users = [added("<｜User｜>", False, normalized=True), added("<｜end▁of▁sentence｜>")]
    users.append(added("<｜Assistant｜>", False, normalized=True))
    roles = ["<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>"]
    huggingface(
        "deepseek", byte_level(DEEPSEEK), users, roles, "".join(roles) + "{{ message.content }}", bytes_()
    )

    # Tokens that take away spaces, as in Phi-4, and words from the list that stay whole
    strip = [added("<|user|>", rstrip=True), added("<|end|>", lstrip=True), added("  ", False)]
    names = ["<|user|>", "<|end|>", "<|user|>"]
    whole = lambda model: model.update(ignore_merges=True)
    huggingface("phi", byte_level([O200K]), strip, names, "", bytes_(), whole)

    for name, patterns in {"trinity": TRINITY, "cohere": COHERE, "raon": RAON}.items():
        before = [cuts.Digits(individual_digits=False)] if name == "trinity" else []
        huggingface(name, byte_level(patterns, before=before), chat, messages, template, bytes_())

    falcon = byte_level(
        [],
        before=[cuts.Punctuation("contiguous")],
        after=[cuts.Digits(individual_digits=False), cuts.Split(Regex("[0-9][0-9][0-9]"), "isolated")],
    )
    huggingface("falcon", falcon, chat, messages, template, bytes_())

    # From characters, as in Llama and Gemma
    spaces = lambda: trainers.BpeTrainer(
        vocab_size=700,
        special_tokens=["<unk>"] + [f"<0x{byte:02X}>" for byte in range(256)],
        limit_alphabet=120,
        show_progress=False,
    )
    unmark = lambda model: None
    back = [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()]
    turns = [added("<s>"), added("</s>"), added("[INST]", False)]
    names = ["<s>", "</s>", "[INST]"]

    def chars(normalizer=None, pre_tokenizer=None, strip=False, **model):
        tokenizer = Tokenizer(models.BPE(unk_token="<unk>", fuse_unk=True, **model))
        if normalizer:
            tokenizer.normalizer = normalizer
        if pre_tokenizer:
            tokenizer.pre_tokenizer = pre_tokenizer
        tokenizer.decoder = decoders.Sequence(back + [decoders.Strip(" ", 1, 0)] * strip)
        return tokenizer

    replace = normalizers.Replace(" ", "▁")
    llama = chars(normalizers.Sequence([normalizers.Prepend("▁"), replace]), strip=True, byte_fallback=True)
    huggingface("llama", llama, turns, names, "[INST]", spaces(), unmark)
    first = cuts.Metaspace("▁", prepend_scheme="first", split=False)
    huggingface("metaspace", chars(None, first, True), turns, names, "[INST]", spaces(), unmark)
    marked = [added("<start_of_turn>", normalized=True), added("<end_of_turn>", False, normalized=True)]
    names = ["<start_of_turn>", "<end_of_turn>", "<end_of_turn>"]
    gemma = chars(replace, cuts.Split(" ", "merged_with_previous"), byte_fallback=True)
    huggingface("gemma", gemma, marked, names, "<end_of_turn>", spaces(), unmark)

    unigram = Tokenizer(models.Unigram())
    unigram.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.NFKC(), replace])
    unigram.decoder = decoders.Sequence(back + [decoders.Strip(" ", 1, 0)])
    trainer = trainers.UnigramTrainer(
        vocab_size=560,
        special_tokens=["<unk>"] + [f"<0x{byte:02X}>" for byte in range(256)],
        unk_token="<unk>",
        show_progress=False,
    )
    fallback = lambda model: model.update(byte_fallback=True)
    huggingface("unigram", unigram, turns, ["<s>", "</s>", "[INST]"], "[INST]", trainer, fallback)

    # LLM-jp says the same with patterns.
    patterns = Tokenizer(models.Unigram())
    begin = normalizers.Replace(Regex(r"(?<!\n)^"), "▁")
    patterns.normalizer = normalizers.Sequence([begin, normalizers.Replace(Regex(" "), "▁")])
    unmark = decoders.Replace(Regex("▁"), " ")
    first = decoders.Replace(Regex(r"(?<!\n)^ "), "")
    steps = [decoders.ByteFallback(), unmark, decoders.Fuse(), first]
    patterns.decoder = decoders.Sequence(steps)
    names = ["<s>", "</s>", "[INST]"]
    huggingface("patterns", patterns, turns, names, "[INST]", trainer, fallback)

    ranks()
    pair_of_files()
    sentences()
    lines()


def ranks():
    """The formats of Kimi, Hunyuan and Mistral, compared with tiktoken"""
    tokenizer = byte_level([QWEN2])
    alphabet = cuts.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(vocab_size=420, initial_alphabet=alphabet, show_progress=False)
    tokenizer.train_from_iterator(LEARN.splitlines(True), trainer)
    chars = {char: byte for byte, char in byte_chars().items()}
    vocab = sorted(tokenizer.get_vocab().items(), key=lambda entry: entry[1])
    tokens = [bytes(chars[char] for char in token) for token, _ in vocab]
    tokens = [bytes([byte]) for byte in range(256)] + [token for token in tokens if len(token) > 1]
    ranked = {token: rank for rank, token in enumerate(tokens)}
    text = [base64.b64encode(token).decode() for token in tokens]

    def result(pattern, control, first, change=lambda text: text):
        count = len(ranked) if first == 0 else 0
        special = {name: count + index for index, name in control.items()}
        encoding = tiktoken.Encoding(
            "tiny", pat_str=pattern, mergeable_ranks={token: rank + first for token, rank in ranked.items()},
            special_tokens=special,
        )
        result = expected(lambda text: encoding.encode(change(text), allowed_special="all"), special)
        hidden = set(special.values())
        for ids in [ids for _, ids in result["texts"] + result["prompts"]]:
            visible = [id for id in ids if id not in hidden]
            result.setdefault("decoded", []).append([ids, encoding.decode(visible)])
        return result

    control = {0: "[BOS]", 1: "<|im_end|>", 5: "<|im_user|>"}
    config = {
        "added_tokens_decoder": {
            str(len(ranked) + index): added(name) for index, name in control.items()
        },
        "auto_map": {"AutoTokenizer": ["tokenization_kimi.TikTokenTokenizer", None]},
        "bos_token": "[BOS]",
        "eos_token": "<|im_end|>",
    }
    lines = "".join(f"{token} {rank}\n" for rank, token in enumerate(text))
    files = {"tiktoken.model": lines, "tokenizer_config.json": config}
    write("kimi", files, result(KIMI, control, 0))

    control = {0: "<|endoftext|>", 1: "<|im_start|>", 2: "<|im_end|>"}
    config = {
        "added_tokens_decoder": {
            str(len(ranked) + index): added(name) for index, name in control.items()
        },
        "tokenizer_class": "Qwen4Tokenizer",
        "eos_token": "<|im_end|>",
    }
    files = {"tiktoken.model": lines, "tokenizer_config.json": config}
    write("qwen4", files, result(QWEN4, control, 0))

    control = {0: "<|endoftext|>", 1: "<|startoftext|>", 3: "<|eos|>", 5: "<|extra_0|>"}
    files = {"hy.tiktoken": lines, "tokenizer_config.json": {"eos_token": "<|eos|>"}}
    write("hunyuan", files, result(HUNYUAN, control, 0, partial(unicodedata.normalize, "NFC")))

    control = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]"}
    file = {
        "config": {
            "pattern": O200K,
            "default_vocab_size": len(ranked) + 10,
            "default_num_special_tokens": 10,
        },
        "vocab": [
            {"rank": rank, "token_bytes": token, "token_str": None}
            for rank, token in enumerate([*text, base64.b64encode(b"not used").decode()])
        ],
        "special_tokens": [
            {"rank": rank, "token_str": name, "is_control": True} for rank, name in control.items()
        ],
    }
    write("mistral", {"tekken.json": file}, result(O200K, control, 10))


def pair_of_files():
    """`vocab.json` and `merges.txt`"""
    tokenizer = byte_level([])
    alphabet = cuts.ByteLevel.alphabet()
    trainer = trainers.BpeTrainer(vocab_size=400, initial_alphabet=alphabet, show_progress=False)
    tokenizer.train_from_iterator(LEARN.splitlines(True), trainer)
    file = json.loads(tokenizer.to_str())["model"]
    merges = "#version: 0.2\n" + "".join(" ".join(pair) + "\n" for pair in file["merges"])
    tokenizer.add_special_tokens(["<|endoftext|>"])
    end = {str(tokenizer.token_to_id("<|endoftext|>")): added("<|endoftext|>")}
    config = {"tokenizer_class": "GPT2Tokenizer", "added_tokens_decoder": end, "eos_token": "<|endoftext|>"}
    result = expected(lambda text: tokenizer.encode(text).ids, ["<|endoftext|>"])
    write("pair", {"vocab.json": file["vocab"], "merges.txt": merges, "tokenizer_config.json": config}, result)


def without_letters(model):
    """The same file without the tokens that are only one letter, as in openPangu"""
    kept, at = b"", 0
    while at < len(model):
        start, sizes = at, []
        for _ in range(2):  # the field, and how long it is
            sizes.append(0)
            for shift in range(0, 64, 7):
                at += 1
                sizes[-1] |= (model[at - 1] & 127) << shift
                if model[at - 1] < 128:
                    break
        assert sizes[0] & 7 == 2
        at += sizes[1]
        part = model[start:at]
        # A token starts with its text.
        is_letter = sizes[0] == 10 and part[2:4] == b"\n\x01" and part[4:5].isalpha()
        kept += b"" if is_letter else part
    return kept


def sentences():
    """`tokenizer.model`, compared with SentencePiece"""
    for name, settings in {
        "sentencepiece": {},
        "sentencepiece_start": {"user_defined_symbols": ["the dog", "Hello"]},
        "sentencepiece_words": {"add_dummy_prefix": False, "user_defined_symbols": ["the dog", "▁▁", "\n", "[", "[\"", "<"]},
        "sentencepiece_letters": {},
        "sentencepiece_unknown": {"byte_fallback": False, "vocab_size": 300},
    }.items():
        model = io.BytesIO()
        settings = {"vocab_size": 560, "byte_fallback": True} | settings
        sentencepiece.SentencePieceTrainer.train(
            sentence_iterator=iter(LEARN.splitlines()), model_writer=model, model_type="bpe",
            normalization_rule_name="identity", remove_extra_whitespaces=False,
            character_coverage=0.98, minloglevel=2, **settings,
        )
        model = model.getvalue()
        if name.endswith(("_letters", "_unknown")):
            model = without_letters(model)
        processor = sentencepiece.SentencePieceProcessor(model_proto=model)
        texts = [text for text in TEXTS if "<s>" not in text]
        result = {
            "texts": [[text, processor.encode(text)] for text in texts],
            # It writes ` ⁇ ` for an unknown token.
            "decoded": [[ids, processor.decode(ids)] for ids in map(processor.encode, texts) if 0 not in ids],
        }
        write(name, {"tokenizer.model": model}, result)


class Lines:
    """`tokenizer.jsonl` of PLaMo. Written after their code, which finds the same with a table."""

    def __init__(self, lines, config):
        self.texts, self.scores, self.bytes, self.control = [], {}, [0] * 256, {}
        for id, (text, score, kind, *_) in enumerate(lines):
            self.texts.append(text.encode())
            if kind == "BYTE":
                self.texts[-1] = bytes([int(text[3:5], 16)])
                self.bytes[self.texts[-1][0]] = id
            elif kind == "NORMAL":
                self.scores[text] = round(score * 1e4), id
            else:
                self.control[text] = id
        self.longest = max(map(len, self.scores))
        chars = config.get("break_around_repeated_chars_threshold")
        spaces = config.get("break_around_consecutive_spaces_threshold")
        runs = [rf"(.)\2{{{chars - 1},}}"] if chars else []
        runs += [f" {{{spaces},}}"] if spaces else []
        self.runs = re.compile(f"({'|'.join(runs)})") if runs else None

    def encode(self, text, control=False):
        """Text that looks like a control token is one if `control` is set."""
        ids = []
        names = "|".join(map(re.escape, self.control)) if control else "(?!)"
        for part in re.split(f"({names})", text):
            if control and part in self.control:
                ids.append(self.control[part])
                continue
            # Newer versions also cut around everything that looks like a control token.
            for part in re.split(r"(<\|plamo:[^|\s]{,64}\|>)", part) if self.runs else [part]:
                start = 0
                for run in self.runs.finditer(part) if self.runs else ():
                    ids += self.piece(part[start : run.start()]) + self.piece(run[0])
                    start = run.end()
                ids += self.piece(part[start:])
        return ids

    def piece(self, text):
        best = [(0, 0, None)] * (len(text) + 1)
        for start in reversed(range(len(text))):
            ways = [(best[start + 1][0] - 10**7, 1, None)]
            for length in range(1, min(self.longest, len(text) - start) + 1):
                if found := self.scores.get(text[start : start + length]):
                    ways.append((best[start + length][0] + found[0], length, found[1]))
            best[start] = max(ways, key=lambda way: (way[0], way[1], way[2] is not None))
        ids, start = [], 0
        while start < len(text):
            _, length, id = best[start]
            ids += [self.bytes[byte] for byte in text[start].encode()] if id is None else [id]
            start += length
        return ids

    def decode(self, ids):
        hidden = set(self.control.values())
        return b"".join(self.texts[id] for id in ids if id not in hidden).decode("utf-8", "replace")


def lines():
    """`tokenizer.jsonl` from Preferred Networks, with and without cuts around long runs"""
    tokenizer = Tokenizer(models.Unigram())
    trainer = trainers.UnigramTrainer(vocab_size=400, show_progress=False)
    tokenizer.train_from_iterator(LEARN.splitlines(True), trainer)
    learned = json.loads(tokenizer.to_str())["model"]["vocab"]
    vocab = [[f"<|plamo:{name}|>", 0.0, "CONTROL"] for name in ("unk", "bos", "eos", "pad")]
    vocab[0][2] = "UNKNOWN"
    vocab += [[f"<0x{byte:02X}>", 0.0, "BYTE"] for byte in range(256)]
    vocab += [[text, round(score, 4), "NORMAL"] for text, score in learned]
    vocab += [["  ", -9.0, "NORMAL"], ["    ", -9.0, "NORMAL"], ["xx", -8.0, "NORMAL"], ["x" * 16, -9.0, "NORMAL"]]
    file = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in vocab)
    names = ["<|plamo:bos|>", "<|plamo:eos|>"]
    config = {"bos_token": names[0], "eos_token": names[1], "tokenizer_class": "Plamo2Tokenizer"}
    newer = {
        **config,
        "tokenizer_class": "Plamo3Tokenizer",
        "break_around_consecutive_spaces_threshold": 2,
        "break_around_repeated_chars_threshold": 4,
    }
    for name, config in {"plamo2": config, "plamo3": newer}.items():
        reference = Lines(vocab, config)
        result = expected(lambda text: reference.encode(text, True), names)
        ids = [ids for _, ids in result["texts"] + result["prompts"]]
        result["decoded"] = [[tokens, reference.decode(tokens)] for tokens in ids]
        write(name, {"tokenizer.jsonl": file, "tokenizer_config.json": config}, result)


def byte_chars():
    visible = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    hidden = [byte for byte in range(256) if byte not in visible]
    return {**{byte: chr(byte) for byte in visible}, **{b: chr(256 + n) for n, b in enumerate(hidden)}}


def texts(out, files):
    result = []
    for file in files:
        with open(file, encoding="utf-8", newline="") as text:
            lines = re.findall(r"[^\n]*\n|[^\n]+$", text.read())
        # Also longer pieces, because some patterns look at several lines
        result += lines + ["".join(lines[start : start + 50]) for start in range(0, len(lines), 50)]
    Path(out).write_text(json.dumps(result + TEXTS))


def other(folder):
    """How to encode and decode with the formats that are not from Hugging Face"""
    if (folder / "tokenizer.model").exists():
        processor = sentencepiece.SentencePieceProcessor(str(folder / "tokenizer.model"))
        return processor.encode, processor.decode
    if (folder / "tokenizer.jsonl").exists():
        vocab = [json.loads(line) for line in (folder / "tokenizer.jsonl").open()]
        reference = Lines(vocab, json.loads((folder / "tokenizer_config.json").read_text()))
        return reference.encode, reference.decode
    if (folder / "vocab.json").exists():
        tokenizer = Tokenizer(models.BPE.from_file(str(folder / "vocab.json"), str(folder / "merges.txt")))
        tokenizer.pre_tokenizer = cuts.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        return lambda text: tokenizer.encode(text).ids, tokenizer.decode
    if (folder / "tekken.json").exists():
        file = json.loads((folder / "tekken.json").read_text())
        config = file["config"]
        first, pattern = config["default_num_special_tokens"], config["pattern"]
        vocab = file["vocab"][: config["default_vocab_size"] - first]
        ranks = {base64.b64decode(token["token_bytes"]): token["rank"] + first for token in vocab}
    else:
        lines = (folder / "tiktoken.model").read_bytes().splitlines()
        ranks = {base64.b64decode(token): int(rank) for token, rank in map(bytes.split, lines)}
        pattern = KIMI
    encoding = tiktoken.Encoding("real", pat_str=pattern, mergeable_ranks=ranks, special_tokens={})
    return encoding.encode_ordinary, encoding.decode


def real(folder, texts, out):
    folder, texts = Path(folder), json.loads(Path(texts).read_text())
    if (folder / "tokenizer.json").exists():
        path = folder / "tokenizer.json"
        added = [token["content"] for token in json.loads(path.read_text())["added_tokens"]]
        tokenizer = Tokenizer.from_file(str(path))
        # Like Transformers, add the tokens that are only in `tokenizer_config.json`.
        config = folder / "tokenizer_config.json"
        config = json.loads(config.read_text()) if config.exists() else {}
        others = config.get("added_tokens_decoder") or {}
        for _, token in sorted(others.items(), key=lambda item: int(item[0])):
            if token["content"] not in added:
                new = AddedToken(token["content"], special=token["special"], normalized=False)
                tokenizer.add_tokens([new])
                added.append(token["content"])
        tokenizer.no_truncation()
        tokenizer.no_padding()
        encode = lambda texts: [e.ids for e in tokenizer.encode_batch(texts, add_special_tokens=False)]
        tokenizer.encode_special_tokens = True
        plain = encode(texts)
        tokenizer.encode_special_tokens = False
        chance = random.Random(0)
        words = [text for text in texts if 0 < len(text) < 200]
        prompts = [
            "".join(chance.choice([chance.choice(added), chance.choice(words)]) for _ in range(8))
            for _ in range(600 if added else 0)
        ]
        decode = [[tokenizer.token_to_id(token)] for token in added[:300]] + [ids for ids in plain if ids][::9]
        result = {
            "texts": plain,
            "prompts": list(zip(prompts, encode(prompts))),
            "decode": [[ids, tokenizer.decode(ids)] for ids in decode],
        }
    else:
        encode, decode = other(folder)
        plain = [encode(text) for text in texts]
        result = {"texts": plain, "decode": [[ids, decode(ids)] for ids in plain if ids][::9]}
    Path(out).write_text(json.dumps(result))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["tiny"]:
            tiny()
        case ["texts", out, *files]:
            texts(out, files)
        case ["real", folder, texts_, out]:
            real(folder, texts_, out)
        case _:
            sys.exit(__doc__)
