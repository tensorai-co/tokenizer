"""The same measurements as `encode.rs`, for other libraries.

    python benches/reference.py FOLDER TEXT
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

folder, text = Path(sys.argv[1]), Path(sys.argv[2]).read_text()[:36_000]


def measure(name, open_, encode, decode):
    def best(times, setup, run):
        results = []
        for _ in range(times):
            value = setup()
            start = time.perf_counter()
            run(value)
            results.append(time.perf_counter() - start)
        return sorted(results)[times // 2] * 1000

    opened = open_()
    tokens = encode(opened)
    print(
        f"{name}: open {best(7, lambda: None, lambda _: open_()):.0f} ms, "
        f"first {best(7, open_, encode):.2f} ms, again {best(40, lambda: opened, encode):.2f} ms, "
        f"decode {best(40, lambda: opened, lambda value: decode(value, tokens)):.2f} ms, "
        f"{len(tokens)} tokens"
    )
    return tokens


if (folder / "tokenizer.json").exists():
    import tokenizers

    path = str(folder / "tokenizer.json")
    if hasattr(tokenizers.Tokenizer, "compile"):  # 1.0
        tokens = measure(
            f"tokenizers {tokenizers.__version__}",
            lambda: tokenizers.Tokenizer.from_file(path).compile(),
            lambda tokenizer: list(tokenizer.encode(text, add_special_tokens=False).ids),
            lambda tokenizer, tokens: tokenizer.decode(tokens),
        )
    else:
        # `encode_batch_fast` leaves out the positions in the text, as all others do.
        tokens = measure(
            f"tokenizers {tokenizers.__version__}",
            lambda: tokenizers.Tokenizer.from_file(path),
            lambda tokenizer: tokenizer.encode_batch_fast([text], add_special_tokens=False)[0].ids,
            lambda tokenizer, tokens: tokenizer.decode(tokens),
        )

try:
    import tiktoken
except ImportError:
    sys.exit()

sys.path.insert(0, str(Path(__file__).parent.parent / "tests"))
import reference

if (folder / "tokenizer.json").exists():
    # The same tokenizer for tiktoken, if the numbers of the tokens are also their order
    file = json.loads((folder / "tokenizer.json").read_text())
    bytes_ = {char: byte for byte, char in reference.byte_chars().items()}
    vocab = file["model"]["vocab"]
    if not all(char in bytes_ for token in list(vocab)[:2000] for char in token):
        sys.exit()
    ranks = {}
    for token, id in vocab.items():
        if all(char in bytes_ for char in token):
            ranks[bytes(bytes_[char] for char in token)] = id
    steps = file["pre_tokenizer"].get("pretokenizers", [file["pre_tokenizer"]])
    patterns = [step["pattern"]["Regex"] for step in steps if step["type"] == "Split"]
    if len(patterns) != 1:
        sys.exit()

    def encoding():
        return tiktoken.Encoding("same", pat_str=patterns[0], mergeable_ranks=ranks, special_tokens={})

    same = measure(
        f"tiktoken {tiktoken.__version__}",
        encoding,
        lambda encoding: encoding.encode_ordinary(text),
        lambda encoding, tokens: encoding.decode(tokens),
    )
    if same != tokens:
        print("  tiktoken gives other tokens")
else:
    measure(
        f"tiktoken {tiktoken.__version__}",
        lambda: reference.other(folder),
        lambda pair: pair[0](text),
        lambda pair, tokens: pair[1](tokens),
    )
