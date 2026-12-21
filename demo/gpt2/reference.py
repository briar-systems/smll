#!/usr/bin/env python3
"""Write reference.json: what PyTorch and Hugging Face produce for GPT-2 (124M).

Reads the files fetch.sh downloaded into out/data/ and nothing from the network.
Needs torch, transformers and safetensors.
"""

import json
import pathlib
import struct
import unicodedata

import safetensors.torch
import tokenizers
import torch
import transformers

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "out" / "data"
OUTPUT = HERE / "reference.json"

REPO = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
END = "<|endoftext|>"
TOP = 10
CONTINUATION = 30
HEADER_PREFIX = 8

# buffers of the original checkpoint that hold the causal mask and no learned weights
MASK_SUFFIXES = (".attn.bias", ".attn.masked_bias")

TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "I've been told they're here, but it's not what we'd expected; you'll see, I'm sure it can't.",
    "In 2023, GPT-2 had 124M parameters; pi is 3.14159 and 1,000,000 is 1e6.",
    "Wait... what?!  #hashtag @user $9.99 (50% off) -- [see: http://example.com/a_b?c=d&e=f]",
    "multiple   spaces\tand\ttabs\n\nand newlines\n  indented line\r\nwindows line",
    "trailing spaces   ",
    " leading space and a trailing newline\n",
    "def f(x):\n    return x**2 + 1  # comment\n",
    "Ça coûte 12 € à Zürich; naïve façade, señor Ångström.",
    "日本語のテキストと中文文本，以及한국어 텍스트。",
    "Emoji 😀🎉👍🏽 and symbols ½ ² ∑ → ≠ ٣٤٥",
    "A\u00a0non-breaking\u3000ideographic\u2003em space and zero\u200bwidth",
    "Text before<|endoftext|>text after <|endoftext|>",
    "",
]

PROMPTS = [
    "Hello, my name is",
    "The capital of France is",
    "Once upon a time, in a land far away, there lived a",
]


def layer_order(name):
    return [(0, int(part), "") if part.isdigit() else (1, 0, part) for part in name.split(".")]


def tensors():
    """Name, dtype and shape of every tensor in the file, blocks in layer order."""
    with open(DATA / "model.safetensors", "rb") as file:
        (size,) = struct.unpack("<Q", file.read(HEADER_PREFIX))
        header = json.loads(file.read(size))
    header.pop("__metadata__", None)
    names = sorted(header, key=layer_order)
    return [{"name": name, "dtype": header[name]["dtype"], "shape": header[name]["shape"]} for name in names]


def model():
    config = transformers.GPT2Config()
    net = transformers.GPT2LMHeadModel(config)
    state = safetensors.torch.load_file(DATA / "model.safetensors")
    result = net.transformer.load_state_dict(state, strict=False)
    assert not result.missing_keys, result.missing_keys
    assert all(key.endswith(MASK_SUFFIXES) for key in result.unexpected_keys), result.unexpected_keys
    net.tie_weights()
    assert net.lm_head.weight is net.transformer.wte.weight
    return config, net.float().eval()


def final_logits(net, ids):
    return net(torch.tensor([ids])).logits[0, -1]


def prompt(tokenizer, net, text):
    ids = tokenizer.encode(text)
    logits = final_logits(net, ids)
    values, indices = torch.topk(logits, TOP)

    greedy = []
    for _ in range(CONTINUATION):
        greedy.append(int(final_logits(net, ids + greedy).argmax()))

    return {
        "text": text,
        "ids": ids,
        "top": [[int(i), float(v)] for i, v in zip(indices, values)],
        "logit_sum": float(logits.double().sum()),
        "logit_max": float(logits.max()),
        "greedy_ids": greedy,
        "greedy_text": tokenizer.decode(greedy, clean_up_tokenization_spaces=False),
    }


def rows(entries):
    return "[\n" + ",\n".join("    " + json.dumps(entry) for entry in entries) + "\n  ]"


def main():
    torch.manual_seed(0)
    tokenizer = transformers.GPT2Tokenizer(vocab=str(DATA / "vocab.json"), merges=str(DATA / "merges.txt"))
    config, net = model()

    tokenization = []
    for text in TEXTS:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids, clean_up_tokenization_spaces=False) == text
        tokenization.append({"text": text, "ids": ids})

    with torch.no_grad():
        prompts = [prompt(tokenizer, net, text) for text in PROMPTS]

    source = {
        "repo": REPO,
        "revision": REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "unicode": unicodedata.unidata_version,
        "dtype": "float32",
        "device": "cpu",
    }
    shape = {
        "vocab_size": config.vocab_size,
        "n_positions": config.n_positions,
        "n_embd": config.n_embd,
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "layer_norm_epsilon": config.layer_norm_epsilon,
        "activation_function": config.activation_function,
    }
    sections = [
        ("source", json.dumps(source)),
        ("config", json.dumps(shape)),
        ("special_tokens", json.dumps({END: tokenizer.convert_tokens_to_ids(END)})),
        ("tokenization", rows(tokenization)),
        ("prompts", rows(prompts)),
        ("tensors", rows(tensors())),
    ]
    OUTPUT.write_text("{\n" + ",\n".join(f"  {json.dumps(name)}: {body}" for name, body in sections) + "\n}\n")
    print(f"{OUTPUT}: {len(tokenization)} texts, {len(prompts)} prompts")


if __name__ == "__main__":
    main()
